//! Safe Rust ABI 210 Phase 2 wrappers on [`MetalCausalGraph`]:
//! configuration, Paged KV pool enablement, and variable-length batched forward.

use std::mem::size_of;
use std::ptr;

use crate::HalError;
use crate::ffi::{
    PrismPhase2ConfigRaw, PrismPhase2StatusRaw, PrismSampleParamsRaw, PrismVarlenBatchDescRaw,
    PrismVarlenSeqDescRaw,
};

use super::async_kv::{build_raw_sample_params, validate_sample_params};
use super::{MetalCausalGraph, MetalSampleParams};

pub const PRISM_KV_BLOCK_SIZE: u32 = 16;
pub const PRISM_MAX_PAGED_SEQS: u32 = 64;
pub const PRISM_MAX_VARLEN_TOKENS: u32 = 512;
pub const PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO: u32 = 0;
pub const PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF: u32 = 1 << 0;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn prism_metal_graph_configure_phase2(
        handle: u64,
        cfg: *const PrismPhase2ConfigRaw,
        out_status_opt: *mut PrismPhase2StatusRaw,
    ) -> i32;
    fn prism_metal_graph_enable_paged_kv(
        handle: u64,
        block_size: u32,
        num_physical_blocks: u32,
    ) -> i32;
    fn prism_metal_graph_forward_varlen_batch(
        handle: u64,
        desc: *const PrismVarlenBatchDescRaw,
        out_logits_opt: *mut f32,
        out_tokens: *mut u32,
    ) -> i32;
}

/// Phase 2 runtime configuration for Paged KV, Varlen batching, and Weight Repack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Phase2Config {
    pub flags: u32,
    pub paged_kv_block_size: u32,
    pub paged_kv_num_blocks: u32,
    pub max_varlen_tokens: u32,
    pub max_paged_seqs: u32,
    pub repack_vram_budget_ratio: f32,
}

impl Default for Phase2Config {
    fn default() -> Self {
        Self {
            flags: PRISM_PHASE2_FLAG_WEIGHT_REPACK_AUTO,
            paged_kv_block_size: 0,
            paged_kv_num_blocks: 0,
            max_varlen_tokens: PRISM_MAX_VARLEN_TOKENS,
            max_paged_seqs: PRISM_MAX_PAGED_SEQS,
            repack_vram_budget_ratio: 0.0,
        }
    }
}

/// Reported backend status after [`MetalCausalGraph::configure_phase2`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Phase2Status {
    pub active_flags: u32,
    pub paged_kv_enabled: bool,
    pub paged_kv_block_size: u32,
    pub paged_kv_num_blocks: u32,
    pub weight_repack_active: bool,
    pub repacked_layer_count: u32,
    pub varlen_batch_supported: bool,
    pub repacked_bytes: u64,
}

impl Phase2Status {
    const fn from_raw(raw: &PrismPhase2StatusRaw) -> Self {
        Self {
            active_flags: raw.active_flags,
            paged_kv_enabled: raw.paged_kv_enabled != 0,
            paged_kv_block_size: raw.paged_kv_block_size,
            paged_kv_num_blocks: raw.paged_kv_num_blocks,
            weight_repack_active: raw.weight_repack_active != 0,
            repacked_layer_count: raw.repacked_layer_count,
            varlen_batch_supported: raw.varlen_batch_supported != 0,
            repacked_bytes: raw.repacked_bytes,
        }
    }
}

/// Per-sequence slice descriptor inside [`VarlenBatchInput`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VarlenSeqDesc {
    pub seq_id: u32,
    pub token_offset: u32,
    pub token_count: u32,
    pub start_pos: u32,
    pub block_table_offset: u32,
    pub num_blocks: u32,
}

/// Input batch descriptor for [`MetalCausalGraph::forward_varlen_batch`].
#[derive(Debug, Clone, Copy)]
pub struct VarlenBatchInput<'a> {
    pub seqs: &'a [VarlenSeqDesc],
    pub block_tables: &'a [u32],
    pub token_ids: &'a [u32],
    pub positions: &'a [u32],
    pub output_mask: &'a [bool],
    pub ple_tok_batch: Option<&'a [f32]>,
    pub sample_params: Option<&'a [MetalSampleParams<'a>]>,
}

fn invalid(msg: impl Into<String>) -> HalError {
    HalError::InvalidArgument(msg.into())
}

fn validate_phase2_config(cfg: Phase2Config) -> Result<PrismPhase2ConfigRaw, HalError> {
    if (cfg.flags & !PRISM_PHASE2_FLAG_WEIGHT_REPACK_OFF) != 0 {
        return Err(invalid(format!("configure_phase2 invalid flags: {:#x}", cfg.flags)));
    }
    if !cfg.repack_vram_budget_ratio.is_finite()
        || !(0.0..=1.0).contains(&cfg.repack_vram_budget_ratio)
    {
        return Err(invalid(format!(
            "configure_phase2 repack_vram_budget_ratio must be finite in [0.0, 1.0], got {}",
            cfg.repack_vram_budget_ratio
        )));
    }
    if cfg.paged_kv_block_size != 0 && cfg.paged_kv_block_size != PRISM_KV_BLOCK_SIZE {
        return Err(invalid(format!(
            "configure_phase2 invalid paged_kv_block_size: {} (only {} supported)",
            cfg.paged_kv_block_size, PRISM_KV_BLOCK_SIZE
        )));
    }
    if cfg.max_varlen_tokens > PRISM_MAX_VARLEN_TOKENS || cfg.max_paged_seqs > PRISM_MAX_PAGED_SEQS {
        return Err(invalid("configure_phase2 max_varlen_tokens or max_paged_seqs exceeds ABI limit"));
    }
    Ok(PrismPhase2ConfigRaw {
        struct_size: size_of::<PrismPhase2ConfigRaw>() as u32,
        flags: cfg.flags,
        paged_kv_block_size: cfg.paged_kv_block_size,
        paged_kv_num_blocks: cfg.paged_kv_num_blocks,
        max_varlen_tokens: cfg.max_varlen_tokens,
        max_paged_seqs: cfg.max_paged_seqs,
        repack_vram_budget_ratio: cfg.repack_vram_budget_ratio,
        reserved: 0,
    })
}

fn validate_varlen_seqs(
    seqs: &[VarlenSeqDesc],
    block_tables_len: usize,
    total_tokens: usize,
    max_seq_len: usize,
) -> Result<Vec<PrismVarlenSeqDescRaw>, HalError> {
    let mut seen_tokens = [false; PRISM_MAX_VARLEN_TOKENS as usize];
    let mut covered_tokens = 0usize;
    let mut seen_seq_ids = 0u64;
    let mut raw_seqs = Vec::with_capacity(seqs.len());

    for seq in seqs {
        if seq.seq_id >= PRISM_MAX_PAGED_SEQS || seq.token_count == 0 {
            return Err(invalid("forward_varlen_batch seq_id out of range or token_count == 0"));
        }
        let seq_bit = 1u64 << seq.seq_id;
        if (seen_seq_ids & seq_bit) != 0 {
            return Err(invalid(format!("forward_varlen_batch duplicate seq_id {}", seq.seq_id)));
        }
        seen_seq_ids |= seq_bit;

        let tok_start = seq.token_offset as usize;
        let tok_end = tok_start
            .checked_add(seq.token_count as usize)
            .ok_or_else(|| invalid("forward_varlen_batch token_offset overflow"))?;
        if tok_end > total_tokens {
            return Err(invalid("forward_varlen_batch seq token slice out of bounds"));
        }
        for seen in &mut seen_tokens[tok_start..tok_end] {
            if *seen {
                return Err(invalid("forward_varlen_batch overlapping token slices"));
            }
            *seen = true;
        }
        covered_tokens += seq.token_count as usize;

        let kv_end = (seq.start_pos as usize)
            .checked_add(seq.token_count as usize)
            .ok_or_else(|| invalid("forward_varlen_batch kv_end overflow"))?;
        if kv_end > max_seq_len {
            return Err(invalid(format!("forward_varlen_batch kv_end {kv_end} > max_seq_len {max_seq_len}")));
        }
        let blk_end = (seq.block_table_offset as usize)
            .checked_add(seq.num_blocks as usize)
            .ok_or_else(|| invalid("forward_varlen_batch block_table overflow"))?;
        let required_blocks = kv_end.div_ceil(PRISM_KV_BLOCK_SIZE as usize);
        if blk_end > block_tables_len || (seq.num_blocks as usize) < required_blocks {
            return Err(invalid("forward_varlen_batch block_table bounds or length insufficient"));
        }
        raw_seqs.push(PrismVarlenSeqDescRaw {
            struct_size: size_of::<PrismVarlenSeqDescRaw>() as u32,
            seq_id: seq.seq_id,
            token_offset: seq.token_offset,
            token_count: seq.token_count,
            start_pos: seq.start_pos,
            block_table_offset: seq.block_table_offset,
            num_blocks: seq.num_blocks,
            reserved: 0,
        });
    }
    if covered_tokens != total_tokens {
        return Err(invalid(format!("forward_varlen_batch covered_tokens {covered_tokens} != total_tokens {total_tokens}")));
    }
    Ok(raw_seqs)
}

fn map_phase2_rc(op: &str, rc: i32) -> Result<(), HalError> {
    match rc {
        0 => Ok(()),
        -2 => Err(HalError::Unavailable(format!("{op} unsupported for this model"))),
        _ => Err(HalError::KernelFailed(format!("{op} returned {rc}"))),
    }
}

struct ValidatedVarlenBuffers {
    raw_seqs: Vec<PrismVarlenSeqDescRaw>,
    mask_bytes: Vec<u8>,
    raw_samples: Vec<PrismSampleParamsRaw>,
    ple_ptr: *const f32,
    output_count: usize,
}

impl MetalCausalGraph {
    /// Returns `true` if the active GPU backend exposes Phase 2 varlen batching symbols.
    #[must_use]
    pub fn supports_phase2_varlen(&self) -> bool {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt.as_ref().is_some_and(|lib| lib.graph_forward_varlen_batch_fn.is_some());
        }
        cfg!(target_os = "macos")
    }

    /// Configures Phase 2 Paged KV, Varlen Batch, and Weight Repack behavior on the GPU graph.
    pub fn configure_phase2(&self, cfg: Phase2Config) -> Result<Phase2Status, HalError> {
        let raw_cfg = validate_phase2_config(cfg)?;
        let mut raw_status = PrismPhase2StatusRaw {
            struct_size: size_of::<PrismPhase2StatusRaw>() as u32,
            ..Default::default()
        };
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_configure_phase2_fn) else {
                return Err(HalError::Unavailable("configure_phase2 symbol missing in plugin".to_owned()));
            };
            // SAFETY: Valid plugin handle, stack-allocated `PrismPhase2ConfigRaw`, and writable status.
            let rc = unsafe { f(self.handle, &raw_cfg, &raw mut raw_status) };
            map_phase2_rc("plugin graph configure_phase2", rc)?;
            return Ok(Phase2Status::from_raw(&raw_status));
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle, stack-allocated config, and writable status.
            let rc = unsafe { prism_metal_graph_configure_phase2(self.handle, &raw_cfg, &raw mut raw_status) };
            map_phase2_rc("prism_metal_graph_configure_phase2", rc)?;
            Ok(Phase2Status::from_raw(&raw_status))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (&raw_cfg, &raw_status);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Enables GPU-resident Paged KV storage with `num_physical_blocks` blocks of `block_size`.
    /// Returns `Ok(false)` when unsupported by the active backend/plugin (`missing symbol` or `rc == -2`).
    pub fn enable_paged_kv(&self, block_size: u32, num_physical_blocks: u32) -> Result<bool, HalError> {
        if block_size != PRISM_KV_BLOCK_SIZE {
            return Err(invalid(format!(
                "enable_paged_kv invalid block_size: {block_size} (only {PRISM_KV_BLOCK_SIZE} supported)"
            )));
        }
        if num_physical_blocks == 0 {
            return Err(invalid("enable_paged_kv num_physical_blocks must be > 0"));
        }
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_enable_paged_kv_fn) else {
                return Ok(false);
            };
            // SAFETY: Valid plugin graph handle and validated non-zero block pool dimensions.
            let rc = unsafe { f(self.handle, block_size, num_physical_blocks) };
            return match rc {
                0 => Ok(true),
                -2 => Ok(false),
                _ => Err(HalError::KernelFailed(format!("plugin graph enable_paged_kv returned {rc}"))),
            };
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle and validated non-zero block pool dimensions.
            let rc = unsafe { prism_metal_graph_enable_paged_kv(self.handle, block_size, num_physical_blocks) };
            match rc {
                0 => Ok(true),
                -2 => Ok(false),
                _ => Err(HalError::KernelFailed(format!("prism_metal_graph_enable_paged_kv returned {rc}"))),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(false)
        }
    }

    fn validate_varlen_batch(
        &self,
        input: &VarlenBatchInput<'_>,
        out_logits: Option<&[f32]>,
        out_tokens_len: usize,
    ) -> Result<ValidatedVarlenBuffers, HalError> {
        let num_seqs = input.seqs.len();
        let total_tokens = input.token_ids.len();
        if num_seqs == 0 || num_seqs > PRISM_MAX_PAGED_SEQS as usize {
            return Err(invalid(format!("forward_varlen_batch requires 1..={PRISM_MAX_PAGED_SEQS} seqs, got {num_seqs}")));
        }
        if total_tokens == 0 || total_tokens > PRISM_MAX_VARLEN_TOKENS as usize {
            return Err(invalid(format!("forward_varlen_batch requires 1..={PRISM_MAX_VARLEN_TOKENS} tokens, got {total_tokens}")));
        }
        if input.positions.len() != total_tokens || input.output_mask.len() != total_tokens {
            return Err(invalid("forward_varlen_batch positions/output_mask length mismatch"));
        }
        if input.token_ids.iter().any(|&t| (t as usize) >= self.vocab_size)
            || input.positions.iter().any(|&p| (p as usize) >= self.max_seq_len)
        {
            return Err(invalid("forward_varlen_batch token_id or position out of bounds"));
        }
        let raw_seqs = validate_varlen_seqs(input.seqs, input.block_tables.len(), total_tokens, self.max_seq_len)?;
        let output_count = input.output_mask.iter().filter(|&&emit| emit).count();
        if out_tokens_len < output_count {
            return Err(invalid(format!("forward_varlen_batch out_tokens len {out_tokens_len} < output_count {output_count}")));
        }
        if let Some(logits) = out_logits {
            let need = output_count.checked_mul(self.vocab_size).ok_or_else(|| invalid("forward_varlen_batch logits size overflow"))?;
            if logits.len() < need {
                return Err(invalid(format!("forward_varlen_batch out_logits len {} < expected {need}", logits.len())));
            }
        }
        let mut raw_samples = Vec::new();
        if let Some(params_slice) = input.sample_params {
            if params_slice.len() != output_count {
                return Err(invalid(format!("forward_varlen_batch sample_params len {} != output_count {output_count}", params_slice.len())));
            }
            raw_samples.reserve_exact(output_count);
            for params in params_slice {
                let history_len = validate_sample_params(params)?;
                raw_samples.push(build_raw_sample_params(self.vocab_size, history_len, params));
            }
        }
        let ple_ptr = if let Some(ple) = input.ple_tok_batch {
            let row_elems = if self.ple_dim > 0 {
                self.num_layers
                    .checked_mul(self.ple_dim)
                    .ok_or_else(|| invalid("forward_varlen_batch PLE row size overflow"))?
            } else {
                let q4_row = self
                    .qwen4_ple_total_embed_dim
                    .load(std::sync::atomic::Ordering::Acquire);
                if q4_row > 0 {
                    q4_row
                } else {
                    return Err(invalid(
                        "forward_varlen_batch ple_tok_batch provided for non-PLE model",
                    ));
                }
            };
            let expected = total_tokens
                .checked_mul(row_elems)
                .ok_or_else(|| invalid("forward_varlen_batch PLE size overflow"))?;
            if ple.len() != expected {
                return Err(invalid(format!(
                    "forward_varlen_batch ple_tok_batch len {} != expected {expected}",
                    ple.len()
                )));
            }
            ple.as_ptr()
        } else {
            ptr::null()
        };
        let mask_bytes: Vec<u8> = input.output_mask.iter().map(|&b| u8::from(b)).collect();
        Ok(ValidatedVarlenBuffers { raw_seqs, mask_bytes, raw_samples, ple_ptr, output_count })
    }

    /// Executes a variable-length (mixed prefill/decode) paged-KV batch pass in a single GPU call.
    pub fn forward_varlen_batch(
        &self,
        input: &VarlenBatchInput<'_>,
        out_logits: Option<&mut [f32]>,
        out_tokens: &mut [u32],
    ) -> Result<(), HalError> {
        let validated = self.validate_varlen_batch(input, out_logits.as_deref(), out_tokens.len())?;
        let logits_ptr = out_logits.map_or(ptr::null_mut(), |b| if b.is_empty() { ptr::null_mut() } else { b.as_mut_ptr() });
        let out_tokens_ptr = if out_tokens.is_empty() { ptr::null_mut() } else { out_tokens.as_mut_ptr() };
        let block_tables_ptr = if input.block_tables.is_empty() { ptr::null() } else { input.block_tables.as_ptr() };
        let sample_ptr = if validated.raw_samples.is_empty() { ptr::null() } else { validated.raw_samples.as_ptr() };
        let total_blocks = u32::try_from(input.block_tables.len())
            .map_err(|_| invalid("forward_varlen_batch block_tables length exceeds u32::MAX"))?;
        let raw_desc = PrismVarlenBatchDescRaw {
            struct_size: size_of::<PrismVarlenBatchDescRaw>() as u32,
            num_seqs: validated.raw_seqs.len() as u32,
            total_tokens: input.token_ids.len() as u32,
            total_blocks,
            num_outputs: validated.output_count as u32,
            reserved: 0,
            seqs: validated.raw_seqs.as_ptr(),
            block_tables: block_tables_ptr,
            token_ids: input.token_ids.as_ptr(),
            positions: input.positions.as_ptr(),
            output_mask: validated.mask_bytes.as_ptr(),
            ple_tok_batch_opt: validated.ple_ptr,
            sample_params_opt: sample_ptr,
        };

        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_forward_varlen_batch_fn) else {
                return Err(HalError::Unavailable("forward_varlen_batch symbol missing in plugin".to_owned()));
            };
            // SAFETY: Valid plugin graph handle; validated descriptors stay alive across the call.
            let rc = unsafe { f(self.handle, &raw_desc, logits_ptr, out_tokens_ptr) };
            return map_phase2_rc("plugin graph forward_varlen_batch", rc);
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle; validated descriptors stay alive across the call.
            let rc = unsafe { prism_metal_graph_forward_varlen_batch(self.handle, &raw_desc, logits_ptr, out_tokens_ptr) };
            map_phase2_rc("prism_metal_graph_forward_varlen_batch", rc)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (&raw_desc, logits_ptr, out_tokens_ptr);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }
}

#[cfg(test)]
#[path = "paged_batch_tests.rs"]
mod tests;

#[cfg(test)]
mod q4_ple_varlen_tests {
    use std::ptr;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use crate::HalError;
    use crate::metal_graph::{
        MetalCausalGraph, PRISM_KV_DTYPE_INT8, VarlenBatchInput, VarlenSeqDesc,
    };

    fn make_q4_ple_stub(q4_total_embed_dim: usize) -> MetalCausalGraph {
        MetalCausalGraph {
            handle: 1,
            vocab_size: 32,
            hidden_size: 16,
            max_seq_len: 64,
            num_layers: 2,
            group_size: 16,
            ple_dim: 0,
            qwen4_hc_count: 0,
            qwen4_hc_lowrank: 0,
            has_gdn: false,
            has_sliding_window: false,
            kv_cache_dtype: PRISM_KV_DTYPE_INT8,
            kv_slot_count: 1,
            qwen4_attached: AtomicBool::new(q4_total_embed_dim > 0),
            has_gpu_ple_table: AtomicBool::new(false),
            has_gpu_embed_ggml: AtomicBool::new(false),
            qwen4_ple_embed_dim: AtomicUsize::new(q4_total_embed_dim),
            qwen4_ple_total_embed_dim: AtomicUsize::new(q4_total_embed_dim),
            plugin: Some((None, ptr::null())),
            external_moe_ctx: Mutex::new(None),
        }
    }

    #[test]
    fn varlen_batch_validation_accepts_q4_ple_row_width_and_rejects_mismatch() {
        let seqs = [VarlenSeqDesc {
            seq_id: 0,
            token_offset: 0,
            token_count: 2,
            start_pos: 0,
            block_table_offset: 0,
            num_blocks: 1,
        }];
        let blocks = [0u32];
        let toks = [1u32, 2];
        let pos = [0u32, 1];
        let mask = [false, true];
        let mut out_tok = [0u32; 1];

        let q4_graph = make_q4_ple_stub(12);
        let good_ple = vec![0.5f32; 2 * 12];
        let good_input = VarlenBatchInput {
            seqs: &seqs,
            block_tables: &blocks,
            token_ids: &toks,
            positions: &pos,
            output_mask: &mask,
            ple_tok_batch: Some(&good_ple),
            sample_params: None,
        };
        // Passes validation and reaches plugin dispatch (missing symbol -> Unavailable, not InvalidArgument).
        assert!(matches!(
            q4_graph.forward_varlen_batch(&good_input, None, &mut out_tok),
            Err(HalError::Unavailable(_))
        ));

        for bad_len in [0usize, 12, 23, 25] {
            let bad_ple = vec![0.0f32; bad_len];
            let bad_input = VarlenBatchInput {
                ple_tok_batch: Some(&bad_ple),
                ..good_input
            };
            assert!(matches!(
                q4_graph.forward_varlen_batch(&bad_input, None, &mut out_tok),
                Err(HalError::InvalidArgument(_))
            ));
        }

        // Model with neither Gemma-4 PLE nor Qwen4 PLE still rejects ple_tok_batch.
        let non_ple_graph = make_q4_ple_stub(0);
        assert!(matches!(
            non_ple_graph.forward_varlen_batch(&good_input, None, &mut out_tok),
            Err(HalError::InvalidArgument(_))
        ));
    }
}
