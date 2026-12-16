//! Safe Rust parameter validation and FFI bridge for GPU-side fused token sampling.

use crate::HalError;
#[cfg(target_os = "macos")]
use std::ptr;

/// Parameters for single-CommandBuffer GPU-side fused token sampling.
#[derive(Debug, Clone, Copy)]
pub struct MetalSampleParams<'a> {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub rng_seed: u64,
    pub history_tokens: &'a [u32],
    pub vocab_bitmask: Option<&'a [u32]>,
}

impl Default for MetalSampleParams<'_> {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            rng_seed: 1,
            history_tokens: &[],
            vocab_bitmask: None,
        }
    }
}

/// Output of GPU-side fused token sampling (`forward_token_sampled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampledToken {
    pub token_id: u32,
    pub nan_detected: bool,
}

#[cfg(target_os = "macos")]
#[repr(C)]
pub(super) struct RawSampleParams {
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: u32,
    repetition_penalty: f32,
    frequency_penalty: f32,
    rng_seed: u64,
    history_tokens: *const u32,
    history_len: u32,
    vocab_bitmask: *const u32,
    vocab_bitmask_words: u32,
}

pub(super) fn forward_token_sampled_impl(
    handle: u64,
    max_seq_len: usize,
    vocab_size: usize,
    is_plugin: bool,
    token_id: u32,
    pos: usize,
    params: &MetalSampleParams<'_>,
) -> Result<SampledToken, HalError> {
    if pos >= max_seq_len || (token_id as usize) >= vocab_size {
        return Err(HalError::InvalidArgument(
            "metal graph token_id or pos out of range".to_owned(),
        ));
    }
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
    let history_len = u32::try_from(params.history_tokens.len()).map_err(|_| {
        HalError::InvalidArgument("metal graph history_tokens exceeds u32::MAX".to_owned())
    })?;
    let pos_u32 = u32::try_from(pos)
        .map_err(|_| HalError::InvalidArgument("metal graph pos exceeds u32::MAX".to_owned()))?;
    if is_plugin {
        let _ = (handle, history_len, pos_u32);
        return Err(HalError::Unavailable(
            "device sampling not available on plugin backend".to_owned(),
        ));
    }
    #[cfg(target_os = "macos")]
    {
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
        let raw = RawSampleParams {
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
        };
        let mut out_token = 0u32;
        let mut nan_flag = 0u8;
        // SAFETY: Valid Metal handle, stack-allocated `RawSampleParams`, and valid slice pointers
        // whose lengths (`history_len`, `mask_words`) are bounded by the borrowed slices.
        let rc = unsafe {
            super::prism_metal_graph_forward_token_sampled(
                handle,
                token_id,
                pos_u32,
                &raw,
                &raw mut out_token,
                &raw mut nan_flag,
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "prism_metal_graph_forward_token_sampled returned {rc}"
            )));
        }
        Ok(SampledToken {
            token_id: out_token,
            nan_detected: nan_flag != 0,
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (handle, history_len, pos_u32);
        Err(HalError::Unavailable("not macOS".to_owned()))
    }
}

#[cfg(test)]
#[path = "sampling_tests.rs"]
mod tests;
