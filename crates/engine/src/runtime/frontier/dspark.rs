//! DSpark block-wise parallel speculative drafter with confidence pruning and exact rollback.

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;
use rayon::prelude::*;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::{load_linear_f32, log_softmax_argmax};

/// Configuration for [`DSparkBlockDrafter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DSparkConfig {
    pub block_size: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub confidence_threshold: f32,
    pub min_cumulative_log_prob: f32,
    pub rms_norm_eps: f32,
}

impl DSparkConfig {
    /// Creates and validates a [`DSparkConfig`].
    pub fn new(
        block_size: usize,
        hidden_size: usize,
        vocab_size: usize,
        confidence_threshold: f32,
        rms_norm_eps: f32,
    ) -> Result<Self, InferError> {
        if block_size == 0 || hidden_size == 0 || vocab_size == 0 {
            return Err(InferError::InvalidRequest(
                "DSparkConfig requires block_size, hidden_size, and vocab_size > 0".to_owned(),
            ));
        }
        if !confidence_threshold.is_finite() || !(0.0..=1.0).contains(&confidence_threshold) {
            return Err(InferError::InvalidRequest(
                "DSparkConfig confidence_threshold must be in [0.0, 1.0]".to_owned(),
            ));
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(InferError::InvalidRequest(
                "DSparkConfig rms_norm_eps must be finite and > 0".to_owned(),
            ));
        }
        Ok(Self {
            block_size,
            hidden_size,
            vocab_size,
            confidence_threshold,
            min_cumulative_log_prob: f32::NEG_INFINITY,
            rms_norm_eps,
        })
    }

    /// Derives [`DSparkConfig`] from [`ModelArchConfig`] (`dspark_block_size`).
    pub fn from_arch(
        arch: &ModelArchConfig,
        confidence_threshold: f32,
    ) -> Result<Self, InferError> {
        Self::new(
            arch.dspark_block_size,
            arch.hidden_size,
            arch.vocab_size,
            confidence_threshold,
            arch.rms_norm_eps,
        )
    }

    /// Sets an optional cumulative log-probability pruning floor for drafted prefixes.
    #[must_use]
    pub const fn with_min_cumulative_log_prob(mut self, floor: f32) -> Self {
        self.min_cumulative_log_prob = floor;
        self
    }
}

/// One speculative draft token produced in parallel for a slot in a DSpark block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DSparkCandidate {
    pub slot_index: usize,
    pub token_id: u32,
    pub log_prob: f32,
    pub prob: f32,
}

/// Output of one [`DSparkBlockDrafter::draft_block`] pass after confidence pruning.
#[derive(Debug, Clone, PartialEq)]
pub struct DSparkDraftBlock {
    pub block_id: u64,
    pub anchor_pos: usize,
    pub candidates: Vec<DSparkCandidate>,
    pub raw_block_len: usize,
    pub pruned_at_slot: Option<usize>,
    pub total_log_prob: f32,
}

impl DSparkDraftBlock {
    #[must_use]
    pub fn pruned_count(&self) -> usize {
        self.raw_block_len.saturating_sub(self.candidates.len())
    }

    #[must_use]
    pub fn token_ids(&self) -> Vec<u32> {
        self.candidates.iter().map(|c| c.token_id).collect()
    }
}

/// Exact rollback snapshot for [`DSparkState`].
#[derive(Debug, Clone, PartialEq)]
pub struct DSparkShadow {
    committed_pos: usize,
    next_block_id: u64,
    committed_tokens: Vec<u32>,
    pending_block: Option<DSparkDraftBlock>,
    drafted_tokens: u64,
    accepted_tokens: u64,
    pruned_tokens: u64,
}

/// Per-request state for DSpark block-wise parallel speculative drafting.
#[derive(Debug, Clone, Default)]
pub struct DSparkState {
    committed_pos: usize,
    next_block_id: u64,
    committed_tokens: Vec<u32>,
    pending_block: Option<DSparkDraftBlock>,
    drafted_tokens: u64,
    accepted_tokens: u64,
    pruned_tokens: u64,
}

impl DSparkState {
    /// Creates an empty [`DSparkState`] positioned at `committed_pos = 0`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`DSparkState`] seeded with an initial prompt position.
    #[must_use]
    pub fn with_pos(committed_pos: usize) -> Self {
        Self {
            committed_pos,
            ..Self::default()
        }
    }

    #[must_use]
    pub const fn committed_pos(&self) -> usize {
        self.committed_pos
    }

    #[must_use]
    pub fn committed_tokens(&self) -> &[u32] {
        &self.committed_tokens
    }

    #[must_use]
    pub fn pending_block(&self) -> Option<&DSparkDraftBlock> {
        self.pending_block.as_ref()
    }

    #[must_use]
    pub const fn drafted_tokens(&self) -> u64 {
        self.drafted_tokens
    }

    #[must_use]
    pub const fn accepted_tokens(&self) -> u64 {
        self.accepted_tokens
    }

    #[must_use]
    pub const fn pruned_tokens(&self) -> u64 {
        self.pruned_tokens
    }

    /// Captures an exact snapshot before target-model verification.
    #[must_use]
    pub fn capture_shadow(&self) -> DSparkShadow {
        DSparkShadow {
            committed_pos: self.committed_pos,
            next_block_id: self.next_block_id,
            committed_tokens: self.committed_tokens.clone(),
            pending_block: self.pending_block.clone(),
            drafted_tokens: self.drafted_tokens,
            accepted_tokens: self.accepted_tokens,
            pruned_tokens: self.pruned_tokens,
        }
    }

    /// Restores exact state from `shadow` (used when rolling back rejected draft blocks).
    pub fn rollback_shadow(&mut self, shadow: &DSparkShadow) {
        self.committed_pos = shadow.committed_pos;
        self.next_block_id = shadow.next_block_id;
        self.committed_tokens.clone_from(&shadow.committed_tokens);
        self.pending_block.clone_from(&shadow.pending_block);
        self.drafted_tokens = shadow.drafted_tokens;
        self.accepted_tokens = shadow.accepted_tokens;
        self.pruned_tokens = shadow.pruned_tokens;
    }

    /// Commits verified accepted tokens and clears any pending draft block.
    pub fn commit_accepted(&mut self, tokens: &[u32]) {
        self.committed_tokens.extend_from_slice(tokens);
        self.committed_pos += tokens.len();
        self.accepted_tokens += tokens.len() as u64;
        self.pending_block = None;
    }
}

/// DSpark fixed-block-size parallel speculative draft head.
pub struct DSparkBlockDrafter {
    config: DSparkConfig,
    slot_embeds: Vec<f32>,
    block_norm: Vec<f32>,
    block_proj: LinearLayer,
    lm_head: LinearLayer,
}

impl DSparkBlockDrafter {
    /// Constructs a [`DSparkBlockDrafter`] and validates all matrix dimensions.
    pub fn new(
        config: DSparkConfig,
        slot_embeds: Vec<f32>,
        block_norm: Vec<f32>,
        block_proj: LinearLayer,
        lm_head: LinearLayer,
    ) -> Result<Self, InferError> {
        let expected_slots = config.block_size * config.hidden_size;
        if slot_embeds.len() != expected_slots {
            return Err(InferError::InvalidRequest(format!(
                "DSpark slot_embeds len {} != {expected_slots}",
                slot_embeds.len()
            )));
        }
        if block_norm.len() != config.hidden_size {
            return Err(InferError::InvalidRequest(format!(
                "DSpark block_norm len {} != {}",
                block_norm.len(),
                config.hidden_size
            )));
        }
        if block_proj.in_dim() != config.hidden_size || block_proj.out_dim() != config.hidden_size {
            return Err(InferError::InvalidRequest(
                "DSpark block_proj must be [hidden_size, hidden_size]".to_owned(),
            ));
        }
        if lm_head.in_dim() != config.hidden_size || lm_head.out_dim() != config.vocab_size {
            return Err(InferError::InvalidRequest(
                "DSpark lm_head must be [vocab_size, hidden_size]".to_owned(),
            ));
        }
        Ok(Self {
            config,
            slot_embeds,
            block_norm,
            block_proj,
            lm_head,
        })
    }

    /// Attempts to load a [`DSparkBlockDrafter`] under `prefix` from [`SafeTensorsStore`].
    pub fn try_load(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        prefix: &str,
        confidence_threshold: f32,
        quant: QuantizationMode,
    ) -> Result<Option<Self>, InferError> {
        let slots_name = format!("{prefix}.slot_embeds.weight");
        if !store.contains(&slots_name) {
            return Ok(None);
        }
        let config = DSparkConfig::from_arch(arch, confidence_threshold)?;
        let (_, slot_embeds) = store.read_f32(&slots_name)?;
        let (_, block_norm) = store.read_f32(&format!("{prefix}.norm.weight"))?;
        let block_proj = load_linear_f32(store, device, &format!("{prefix}.proj"), quant)?;
        let lm_head = if store.contains(&format!("{prefix}.lm_head.weight")) {
            load_linear_f32(store, device, &format!("{prefix}.lm_head"), quant)?
        } else {
            load_linear_f32(store, device, "lm_head", quant)?
        };
        Self::new(config, slot_embeds, block_norm, block_proj, lm_head).map(Some)
    }

    #[must_use]
    pub const fn config(&self) -> DSparkConfig {
        self.config
    }

    /// Produces up to `block_size` candidate tokens in parallel, applying confidence pruning.
    pub fn draft_block(
        &self,
        device: &HalDevice,
        context_hidden: &[f32],
        state: &mut DSparkState,
    ) -> Result<DSparkDraftBlock, InferError> {
        let b = self.config.block_size;
        let h = self.config.hidden_size;
        let v = self.config.vocab_size;
        if context_hidden.len() != h {
            return Err(InferError::InvalidRequest(format!(
                "DSpark context_hidden len {} != {h}",
                context_hidden.len()
            )));
        }

        let mut slot_inputs = vec![0.0_f32; b * h];
        for s in 0..b {
            let dst = &mut slot_inputs[s * h..(s + 1) * h];
            let emb = &self.slot_embeds[s * h..(s + 1) * h];
            for ((d, &ctx), &e) in dst.iter_mut().zip(context_hidden.iter()).zip(emb.iter()) {
                *d = ctx + e;
            }
        }

        let mut projected = vec![0.0_f32; b * h];
        self.block_proj
            .forward_batch(device, b, &slot_inputs, &mut projected)?;

        let mut normed = vec![0.0_f32; b * h];
        for s in 0..b {
            let src = &projected[s * h..(s + 1) * h];
            let dst = &mut normed[s * h..(s + 1) * h];
            device.rmsnorm_f32(src, &self.block_norm, self.config.rms_norm_eps, dst)?;
        }

        let mut logits = vec![0.0_f32; b * v];
        self.lm_head.forward_batch(device, b, &normed, &mut logits)?;

        let raw_slots: Vec<DSparkCandidate> = logits
            .par_chunks_exact(v)
            .enumerate()
            .map(|(slot_index, slot_logits)| {
                let (token_id, log_prob, prob) = log_softmax_argmax(slot_logits)?;
                Ok(DSparkCandidate {
                    slot_index,
                    token_id,
                    log_prob,
                    prob,
                })
            })
            .collect::<Result<Vec<_>, InferError>>()?;

        let mut candidates = Vec::with_capacity(b);
        let mut total_log_prob = 0.0_f32;
        let mut pruned_at_slot = None;
        for cand in raw_slots {
            let next_cum = total_log_prob + cand.log_prob;
            let below_prob = cand.prob < self.config.confidence_threshold;
            let below_cum = next_cum < self.config.min_cumulative_log_prob;
            if below_prob || below_cum {
                pruned_at_slot = Some(cand.slot_index);
                break;
            }
            total_log_prob = next_cum;
            candidates.push(cand);
        }

        let block = DSparkDraftBlock {
            block_id: state.next_block_id,
            anchor_pos: state.committed_pos,
            raw_block_len: b,
            pruned_at_slot,
            total_log_prob,
            candidates,
        };
        state.next_block_id += 1;
        state.drafted_tokens += block.candidates.len() as u64;
        state.pruned_tokens += block.pruned_count() as u64;
        state.pending_block = Some(block.clone());
        Ok(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_protocol::AccelBackend;

    fn make_drafter(
        dev: &HalDevice,
        block_size: usize,
        threshold: f32,
        lm_weights: Vec<f32>,
    ) -> Result<DSparkBlockDrafter, InferError> {
        let h = 4usize;
        let v = 6usize;
        let cfg = DSparkConfig::new(block_size, h, v, threshold, 1e-6)?;
        let eye_h = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let mut slot_embeds = vec![0.0_f32; block_size * h];
        for s in 0..block_size {
            slot_embeds[s * h + (s % h)] = 2.0;
        }
        if block_size > 2 {
            // Cancel context_hidden[0] on slot 2 so slot 2 yields flat low-confidence logits.
            slot_embeds[2 * h] = -1.0;
            slot_embeds[2 * h + 1] = -0.1;
            slot_embeds[2 * h + 2] = 0.0;
        }
        let proj = LinearLayer::from_f32(dev, h, h, eye_h, None, QuantizationMode::Float)?;
        let lm_head = LinearLayer::from_f32(dev, v, h, lm_weights, None, QuantizationMode::Float)?;
        DSparkBlockDrafter::new(cfg, slot_embeds, vec![1.0_f32; h], proj, lm_head)
    }

    #[test]
    fn dspark_drafts_parallel_block_and_prunes_low_confidence() -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut lm_weights = vec![0.0_f32; 6 * 4];
        // Slot 0 adds +0.5 on dim 0 -> token 2 strong; slot 3 adds +2.0 on dim 3 -> uniform/weak.
        lm_weights[2 * 4] = 8.0;
        lm_weights[4 * 4 + 1] = 6.0;
        lm_weights[5 * 4 + 2] = 0.05;

        let drafter = make_drafter(&dev, 4, 0.45, lm_weights)?;
        let mut state = DSparkState::with_pos(10);
        let shadow = state.capture_shadow();

        let block = drafter.draft_block(&dev, &[1.0, 0.1, 0.0, 0.0], &mut state)?;
        assert_eq!(block.raw_block_len, 4);
        assert_eq!(block.anchor_pos, 10);
        assert_eq!(block.candidates.len(), 2, "expected pruning at slot 2");
        assert_eq!(block.pruned_at_slot, Some(2));
        assert_eq!(block.candidates[0].token_id, 2);
        assert_eq!(block.candidates[1].token_id, 4);
        assert!(block.candidates.iter().all(|c| c.prob >= 0.45 && c.log_prob <= 0.0));
        assert_eq!(state.drafted_tokens(), 2);
        assert_eq!(state.pruned_tokens(), 2);

        state.commit_accepted(&[2]);
        assert_eq!(state.committed_pos(), 11);
        assert_eq!(state.committed_tokens(), &[2]);

        state.rollback_shadow(&shadow);
        assert_eq!(state.committed_pos(), 10);
        assert!(state.committed_tokens().is_empty());
        assert!(state.pending_block().is_none());
        assert_eq!(state.drafted_tokens(), 0);
        Ok(())
    }
}
