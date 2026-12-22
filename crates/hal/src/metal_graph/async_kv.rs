//! Safe Rust FFI wrappers on [`MetalCausalGraph`] for Wave 4 (ABI 210) Metal HAL entrypoints:
//! 1-step double-buffered async sampled decode, block-level KV cache export/import, and GDN
//! recurrent state snapshot/restore.

use std::ptr;

use crate::HalError;
use crate::ffi::{GraphForwardTokenSampledFn, PrismSampleParamsRaw};

use super::{MetalCausalGraph, MetalSampleParams, SampledToken};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn prism_metal_graph_submit_token_sampled(
        handle: u64,
        token_id: u32,
        pos: u32,
        params: *const PrismSampleParamsRaw,
    ) -> i32;
    fn prism_metal_graph_await_token_sampled(
        handle: u64,
        out_token: *mut u32,
        out_nan_flag: *mut u8,
    ) -> i32;
    fn prism_metal_graph_cancel_pending_async(handle: u64) -> i32;
    fn prism_metal_graph_kv_block_bytes(
        handle: u64,
        block_tokens: u32,
        out_bytes: *mut u64,
    ) -> i32;
    fn prism_metal_graph_kv_export_blocks(
        handle: u64,
        slot_idx: u32,
        block_tokens: u32,
        block_indices: *const u32,
        num_blocks: u32,
        out_buf: *mut u8,
        out_buf_bytes: usize,
    ) -> i32;
    fn prism_metal_graph_kv_import_blocks(
        handle: u64,
        slot_idx: u32,
        block_tokens: u32,
        block_indices: *const u32,
        num_blocks: u32,
        in_buf: *const u8,
        in_buf_bytes: usize,
    ) -> i32;
    fn prism_metal_graph_gdn_state_bytes(handle: u64, out_bytes: *mut u64) -> i32;
    fn prism_metal_graph_gdn_snapshot(
        handle: u64,
        out_buf: *mut u8,
        out_buf_bytes: usize,
    ) -> i32;
    fn prism_metal_graph_gdn_restore(
        handle: u64,
        in_buf: *const u8,
        in_buf_bytes: usize,
    ) -> i32;
}

pub(super) fn validate_sample_params(params: &MetalSampleParams<'_>) -> Result<u32, HalError> {
    if !params.temperature.is_finite()
        || params.temperature < 0.0
        || !params.top_p.is_finite()
        || !params.min_p.is_finite()
        || !params.repetition_penalty.is_finite()
        || !params.frequency_penalty.is_finite()
    {
        return Err(HalError::InvalidArgument(
            "metal graph sampling params must be finite with non-negative temperature".to_owned(),
        ));
    }
    if params.vocab_bitmask.is_some_and(<[u32]>::is_empty) {
        return Err(HalError::InvalidArgument(
            "metal graph vocab_bitmask must be non-empty when provided".to_owned(),
        ));
    }
    u32::try_from(params.history_tokens.len()).map_err(|_| {
        HalError::InvalidArgument("metal graph history_tokens exceeds u32::MAX".to_owned())
    })
}

fn validate_sample_submit_args(
    max_seq_len: usize,
    vocab_size: usize,
    token_id: u32,
    pos: usize,
    params: &MetalSampleParams<'_>,
) -> Result<(u32, u32), HalError> {
    if pos >= max_seq_len || (token_id as usize) >= vocab_size {
        return Err(HalError::InvalidArgument(
            "metal graph token_id or pos out of range".to_owned(),
        ));
    }
    let history_len = validate_sample_params(params)?;
    let pos_u32 = u32::try_from(pos)
        .map_err(|_| HalError::InvalidArgument("metal graph pos exceeds u32::MAX".to_owned()))?;
    Ok((pos_u32, history_len))
}

pub(super) fn build_raw_sample_params(
    vocab_size: usize,
    history_len: u32,
    params: &MetalSampleParams<'_>,
) -> PrismSampleParamsRaw {
    let max_mask_words = vocab_size.div_ceil(32);
    let (mask_ptr, mask_words) = match params.vocab_bitmask {
        Some(mask) => (mask.as_ptr(), mask.len().min(max_mask_words) as u32),
        None => (ptr::null(), 0),
    };
    let hist_ptr = if history_len > 0 {
        params.history_tokens.as_ptr()
    } else {
        ptr::null()
    };
    PrismSampleParamsRaw {
        temperature: params.temperature,
        top_p: params.top_p,
        min_p: params.min_p,
        top_k: params.top_k,
        repetition_penalty: params.repetition_penalty,
        frequency_penalty: params.frequency_penalty,
        rng_seed: params.rng_seed,
        history_tokens: hist_ptr,
        history_len,
        vocab_bitmask: mask_ptr,
        vocab_bitmask_words: mask_words,
    }
}

impl MetalCausalGraph {
    pub(super) fn forward_token_sampled_plugin(
        &self,
        f: GraphForwardTokenSampledFn,
        token_id: u32,
        pos: usize,
        params: &MetalSampleParams<'_>,
    ) -> Result<SampledToken, HalError> {
        let (pos_u32, history_len) = validate_sample_submit_args(
            self.max_seq_len,
            self.vocab_size,
            token_id,
            pos,
            params,
        )?;
        let raw = build_raw_sample_params(self.vocab_size, history_len, params);
        let mut out_token = 0u32;
        let mut nan_flag = 0u8;
        // SAFETY: Valid plugin graph handle, stack-allocated `PrismSampleParamsRaw`, and slice
        // pointers bounded by validated `history_len` and `vocab_bitmask_words`.
        let rc = unsafe {
            f(
                self.handle,
                token_id,
                pos_u32,
                &raw,
                &raw mut out_token,
                &raw mut nan_flag,
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "prism_cuda_graph_forward_token_sampled returned {rc}"
            )));
        }
        Ok(SampledToken {
            token_id: out_token,
            nan_detected: nan_flag != 0,
        })
    }

    /// Returns `true` when 1-step double-buffered async device sampling (`submit_token_sampled` / `await_token_sampled`) is supported.
    #[must_use]
    pub fn supports_async_device_sampling(&self) -> bool {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt.as_ref().is_some_and(|lib| {
                lib.graph_submit_token_sampled_fn.is_some()
                    && lib.graph_await_token_sampled_fn.is_some()
                    && lib.graph_cancel_pending_async_fn.is_some()
            });
        }
        cfg!(target_os = "macos")
    }

    fn validate_kv_transfer(
        &self,
        slot_idx: u32,
        block_tokens: u32,
        block_indices: &[u32],
    ) -> Result<u32, HalError> {
        if slot_idx >= self.kv_slot_count {
            return Err(HalError::InvalidArgument(format!(
                "kv slot index {slot_idx} >= kv_slot_count {}",
                self.kv_slot_count
            )));
        }
        if block_tokens == 0 {
            return Err(HalError::InvalidArgument(
                "metal graph kv block_tokens must be > 0".to_owned(),
            ));
        }
        let num_blocks = u32::try_from(block_indices.len()).map_err(|_| {
            HalError::InvalidArgument("metal graph block_indices exceeds u32::MAX".to_owned())
        })?;
        let max_seq = self.max_seq_len as u64;
        for &blk in block_indices {
            let end = u64::from(blk)
                .checked_mul(u64::from(block_tokens))
                .and_then(|start| start.checked_add(u64::from(block_tokens)))
                .ok_or_else(|| {
                    HalError::InvalidArgument("metal graph kv block range overflow".to_owned())
                })?;
            if end > max_seq {
                return Err(HalError::InvalidArgument(format!(
                    "metal graph kv block {blk} (block_tokens={block_tokens}) exceeds max_seq_len {}",
                    self.max_seq_len
                )));
            }
        }
        Ok(num_blocks)
    }

    /// Submits a 1-token forward + GPU-side fused sampling pass asynchronously (1-step double-buffered).
    pub fn submit_token_sampled(
        &self,
        token_id: u32,
        pos: usize,
        params: &MetalSampleParams<'_>,
    ) -> Result<(), HalError> {
        let (pos_u32, history_len) =
            validate_sample_submit_args(self.max_seq_len, self.vocab_size, token_id, pos, params)?;
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_submit_token_sampled_fn)
            else {
                return Err(HalError::Unavailable(
                    "async device sampling symbol missing in plugin".to_owned(),
                ));
            };
            let raw = build_raw_sample_params(self.vocab_size, history_len, params);
            // SAFETY: Valid plugin graph handle, stack-allocated `PrismSampleParamsRaw`, and slice
            // pointers bounded by validated `history_len` and `vocab_bitmask_words`.
            let rc = unsafe { f(self.handle, token_id, pos_u32, &raw) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_submit_token_sampled returned {rc}"
                )));
            }
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            let raw = build_raw_sample_params(self.vocab_size, history_len, params);
            // SAFETY: Valid Metal handle, stack-allocated `PrismSampleParamsRaw`, and borrowed slice
            // pointers whose lengths (`history_len`, `vocab_bitmask_words`) are bounded by the slices.
            let rc = unsafe {
                prism_metal_graph_submit_token_sampled(self.handle, token_id, pos_u32, &raw)
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_submit_token_sampled returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (pos_u32, history_len);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Awaits completion of the pending async sampled token submitted via [`Self::submit_token_sampled`].
    pub fn await_token_sampled(&self) -> Result<SampledToken, HalError> {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_await_token_sampled_fn)
            else {
                return Err(HalError::Unavailable(
                    "async device sampling symbol missing in plugin".to_owned(),
                ));
            };
            let mut out_token = 0u32;
            let mut nan_flag = 0u8;
            // SAFETY: Valid plugin graph handle and stack-allocated writable output pointers.
            let rc = unsafe { f(self.handle, &raw mut out_token, &raw mut nan_flag) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_await_token_sampled returned {rc}"
                )));
            }
            return Ok(SampledToken {
                token_id: out_token,
                nan_detected: nan_flag != 0,
            });
        }
        #[cfg(target_os = "macos")]
        {
            let mut out_token = 0u32;
            let mut nan_flag = 0u8;
            // SAFETY: Valid Metal handle and stack-allocated writable output pointers.
            let rc = unsafe {
                prism_metal_graph_await_token_sampled(
                    self.handle,
                    &raw mut out_token,
                    &raw mut nan_flag,
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_await_token_sampled returned {rc}"
                )));
            }
            Ok(SampledToken {
                token_id: out_token,
                nan_detected: nan_flag != 0,
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Drains and clears any pending asynchronous sampled command buffer without reading outputs.
    pub fn cancel_pending_async(&self) -> Result<(), HalError> {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_cancel_pending_async_fn)
            else {
                return Err(HalError::Unavailable(
                    "async device sampling symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid plugin graph handle.
            let rc = unsafe { f(self.handle) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_cancel_pending_async returned {rc}"
                )));
            }
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle.
            let rc = unsafe { prism_metal_graph_cancel_pending_async(self.handle) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_cancel_pending_async returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Returns the host byte size required to export/import a single KV cache block of `block_tokens`.
    pub fn kv_block_bytes(&self, block_tokens: u32) -> Result<usize, HalError> {
        if block_tokens == 0 {
            return Err(HalError::InvalidArgument(
                "metal graph kv block_tokens must be > 0".to_owned(),
            ));
        }
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_kv_block_bytes_fn)
            else {
                return Err(HalError::Unavailable(
                    "kv block paging symbol missing in plugin".to_owned(),
                ));
            };
            let mut bytes = 0u64;
            // SAFETY: Valid plugin graph handle and non-null stack output pointer.
            let rc = unsafe { f(self.handle, block_tokens, &raw mut bytes) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_kv_block_bytes returned {rc}"
                )));
            }
            return usize::try_from(bytes).map_err(|_| {
                HalError::InvalidArgument("kv_block_bytes exceeds host usize".to_owned())
            });
        }
        #[cfg(target_os = "macos")]
        {
            let mut bytes = 0u64;
            // SAFETY: Valid Metal handle and non-null stack output pointer.
            let rc = unsafe {
                prism_metal_graph_kv_block_bytes(self.handle, block_tokens, &raw mut bytes)
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_kv_block_bytes returned {rc}"
                )));
            }
            usize::try_from(bytes).map_err(|_| {
                HalError::InvalidArgument("kv_block_bytes exceeds host usize".to_owned())
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Exports packed KV cache blocks for `block_indices` from `slot_idx` into `out_buf`.
    pub fn export_kv_blocks(
        &self,
        slot_idx: u32,
        block_tokens: u32,
        block_indices: &[u32],
        out_buf: &mut [u8],
    ) -> Result<(), HalError> {
        let num_blocks = self.validate_kv_transfer(slot_idx, block_tokens, block_indices)?;
        if num_blocks > 0 {
            let blk_bytes = self.kv_block_bytes(block_tokens)?;
            let need = blk_bytes.checked_mul(block_indices.len()).ok_or_else(|| {
                HalError::InvalidArgument("export_kv_blocks size overflow".to_owned())
            })?;
            if out_buf.len() < need {
                return Err(HalError::InvalidArgument(format!(
                    "export_kv_blocks buffer too small: {} < {need}",
                    out_buf.len()
                )));
            }
        }
        let idx_ptr = if num_blocks > 0 {
            block_indices.as_ptr()
        } else {
            ptr::null()
        };
        let buf_ptr = if out_buf.is_empty() {
            ptr::null_mut()
        } else {
            out_buf.as_mut_ptr()
        };
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_kv_export_blocks_fn)
            else {
                return Err(HalError::Unavailable(
                    "kv block paging symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid plugin handle, validated `num_blocks`, and `out_buf` sized >= `need`.
            let rc = unsafe {
                f(
                    self.handle,
                    slot_idx,
                    block_tokens,
                    idx_ptr,
                    num_blocks,
                    buf_ptr,
                    out_buf.len(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_kv_export_blocks returned {rc}"
                )));
            }
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal handle, validated `num_blocks`, and `out_buf` sized >= `need`.
            let rc = unsafe {
                prism_metal_graph_kv_export_blocks(
                    self.handle,
                    slot_idx,
                    block_tokens,
                    idx_ptr,
                    num_blocks,
                    buf_ptr,
                    out_buf.len(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_kv_export_blocks returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (idx_ptr, buf_ptr);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Imports packed KV cache blocks for `block_indices` from `in_buf` into `slot_idx`.
    pub fn import_kv_blocks(
        &self,
        slot_idx: u32,
        block_tokens: u32,
        block_indices: &[u32],
        in_buf: &[u8],
    ) -> Result<(), HalError> {
        let num_blocks = self.validate_kv_transfer(slot_idx, block_tokens, block_indices)?;
        if num_blocks > 0 {
            let blk_bytes = self.kv_block_bytes(block_tokens)?;
            let need = blk_bytes.checked_mul(block_indices.len()).ok_or_else(|| {
                HalError::InvalidArgument("import_kv_blocks size overflow".to_owned())
            })?;
            if in_buf.len() < need {
                return Err(HalError::InvalidArgument(format!(
                    "import_kv_blocks buffer too small: {} < {need}",
                    in_buf.len()
                )));
            }
        }
        let idx_ptr = if num_blocks > 0 {
            block_indices.as_ptr()
        } else {
            ptr::null()
        };
        let buf_ptr = if in_buf.is_empty() {
            ptr::null()
        } else {
            in_buf.as_ptr()
        };
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_kv_import_blocks_fn)
            else {
                return Err(HalError::Unavailable(
                    "kv block paging symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid plugin handle, validated `num_blocks`, and `in_buf` sized >= `need`.
            let rc = unsafe {
                f(
                    self.handle,
                    slot_idx,
                    block_tokens,
                    idx_ptr,
                    num_blocks,
                    buf_ptr,
                    in_buf.len(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_kv_import_blocks returned {rc}"
                )));
            }
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal handle, validated `num_blocks`, and `in_buf` sized >= `need`.
            let rc = unsafe {
                prism_metal_graph_kv_import_blocks(
                    self.handle,
                    slot_idx,
                    block_tokens,
                    idx_ptr,
                    num_blocks,
                    buf_ptr,
                    in_buf.len(),
                )
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_kv_import_blocks returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (idx_ptr, buf_ptr);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Returns the total byte size required to snapshot/restore all GDN recurrent state buffers.
    pub fn gdn_state_bytes(&self) -> Result<usize, HalError> {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_gdn_state_bytes_fn)
            else {
                return Err(HalError::Unavailable(
                    "gdn state snapshot symbol missing in plugin".to_owned(),
                ));
            };
            let mut bytes = 0u64;
            // SAFETY: Valid plugin graph handle and non-null stack output pointer.
            let rc = unsafe { f(self.handle, &raw mut bytes) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_gdn_state_bytes returned {rc}"
                )));
            }
            return usize::try_from(bytes).map_err(|_| {
                HalError::InvalidArgument("gdn_state_bytes exceeds host usize".to_owned())
            });
        }
        #[cfg(target_os = "macos")]
        {
            let mut bytes = 0u64;
            // SAFETY: Valid Metal handle and non-null stack output pointer.
            let rc = unsafe { prism_metal_graph_gdn_state_bytes(self.handle, &raw mut bytes) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_gdn_state_bytes returned {rc}"
                )));
            }
            usize::try_from(bytes).map_err(|_| {
                HalError::InvalidArgument("gdn_state_bytes exceeds host usize".to_owned())
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Snapshots all GDN recurrent state (`convState` + `ssmState`) into `out_buf`.
    pub fn gdn_snapshot(&self, out_buf: &mut [u8]) -> Result<(), HalError> {
        let need = self.gdn_state_bytes()?;
        if out_buf.len() < need {
            return Err(HalError::InvalidArgument(format!(
                "gdn_snapshot buffer too small: {} < {need}",
                out_buf.len()
            )));
        }
        let buf_ptr = if out_buf.is_empty() {
            ptr::null_mut()
        } else {
            out_buf.as_mut_ptr()
        };
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_gdn_snapshot_fn) else {
                return Err(HalError::Unavailable(
                    "gdn state snapshot symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid plugin handle and `out_buf` verified to have length >= `need`.
            let rc = unsafe { f(self.handle, buf_ptr, out_buf.len()) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_gdn_snapshot returned {rc}"
                )));
            }
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal handle and `out_buf` verified to have length >= `need`.
            let rc = unsafe { prism_metal_graph_gdn_snapshot(self.handle, buf_ptr, out_buf.len()) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_gdn_snapshot returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (buf_ptr, out_buf);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }

    /// Restores all GDN recurrent state (`convState` + `ssmState`) from `in_buf`.
    pub fn gdn_restore(&self, in_buf: &[u8]) -> Result<(), HalError> {
        let need = self.gdn_state_bytes()?;
        if in_buf.len() < need {
            return Err(HalError::InvalidArgument(format!(
                "gdn_restore buffer too small: {} < {need}",
                in_buf.len()
            )));
        }
        let buf_ptr = if in_buf.is_empty() {
            ptr::null()
        } else {
            in_buf.as_ptr()
        };
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let Some(f) = lib_opt.as_ref().and_then(|lib| lib.graph_gdn_restore_fn) else {
                return Err(HalError::Unavailable(
                    "gdn state restore symbol missing in plugin".to_owned(),
                ));
            };
            // SAFETY: Valid plugin handle and `in_buf` verified to have length >= `need`.
            let rc = unsafe { f(self.handle, buf_ptr, in_buf.len()) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "plugin graph_gdn_restore returned {rc}"
                )));
            }
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal handle and `in_buf` verified to have length >= `need`.
            let rc = unsafe { prism_metal_graph_gdn_restore(self.handle, buf_ptr, in_buf.len()) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_gdn_restore returned {rc}"
                )));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (buf_ptr, in_buf);
            Err(HalError::Unavailable("not macOS".to_owned()))
        }
    }
}

#[cfg(test)]
#[path = "async_kv_tests.rs"]
mod tests;
