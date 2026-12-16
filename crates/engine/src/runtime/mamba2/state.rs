//! Per-layer Mamba-2 recurrent SSD + causal conv1d state and exact shadow checkpoints.

use prism_hal::HalDevice;

use crate::error::InferError;

use super::kernel::Mamba2Dims;

/// Per-layer Mamba-2 recurrent state holding the rolling causal `conv1d` buffer
/// `[conv_dim, d_conv - 1]` and the recurrent SSD matrix `[nheads, headdim, d_state]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2LayerState {
    /// Rolling causal conv1d history buffer of shape `[conv_dim, d_conv - 1]` (row-major).
    pub conv_state: Vec<f32>,
    /// Recurrent SSD state of shape `[nheads, headdim, d_state]` (row-major).
    pub ssm_state: Vec<f32>,
    pub conv_dim: usize,
    pub conv_state_len: usize,
    pub nheads: usize,
    pub headdim: usize,
    pub d_state: usize,
}

impl Mamba2LayerState {
    /// Allocates zero-initialized `conv_state` and `ssm_state` buffers.
    #[must_use]
    pub fn new(
        conv_dim: usize,
        d_conv: usize,
        nheads: usize,
        headdim: usize,
        d_state: usize,
    ) -> Self {
        let conv_state_len = d_conv.saturating_sub(1);
        let conv_elems = conv_dim.saturating_mul(conv_state_len);
        let ssm_elems = nheads.saturating_mul(headdim).saturating_mul(d_state);
        Self {
            conv_state: vec![0.0; conv_elems],
            ssm_state: vec![0.0; ssm_elems],
            conv_dim,
            conv_state_len,
            nheads,
            headdim,
            d_state,
        }
    }

    /// Validated constructor checking non-zero dimensions and arithmetic overflow.
    pub fn try_new(
        conv_dim: usize,
        d_conv: usize,
        nheads: usize,
        headdim: usize,
        d_state: usize,
    ) -> Result<Self, InferError> {
        if conv_dim == 0 || nheads == 0 || headdim == 0 || d_state == 0 {
            return Err(InferError::InvalidRequest(
                "Mamba2LayerState dimensions (conv_dim/nheads/headdim/d_state) must be > 0"
                    .to_owned(),
            ));
        }
        let conv_state_len = d_conv.saturating_sub(1);
        let conv_elems = conv_dim.checked_mul(conv_state_len).ok_or_else(|| {
            InferError::InvalidRequest("Mamba2LayerState conv_state size overflow".to_owned())
        })?;
        let ssm_elems = nheads
            .checked_mul(headdim)
            .and_then(|v| v.checked_mul(d_state))
            .ok_or_else(|| {
                InferError::InvalidRequest("Mamba2LayerState ssm_state size overflow".to_owned())
            })?;
        Ok(Self {
            conv_state: vec![0.0; conv_elems],
            ssm_state: vec![0.0; ssm_elems],
            conv_dim,
            conv_state_len,
            nheads,
            headdim,
            d_state,
        })
    }

    /// Allocates state matching validated [`Mamba2Dims`].
    pub fn from_dims(dims: &Mamba2Dims) -> Result<Self, InferError> {
        dims.validate()?;
        Self::try_new(
            dims.conv_dim(),
            dims.d_conv,
            dims.nheads,
            dims.headdim,
            dims.d_state,
        )
    }

    /// Returns total scalar elements across `conv_state` and `ssm_state`.
    #[must_use]
    pub fn total_elems(&self) -> usize {
        self.conv_state.len().saturating_add(self.ssm_state.len())
    }

    /// Fast zeroing of both `conv_state` and `ssm_state`.
    pub fn clear(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
    }

    /// Volatile secure zeroing of both `conv_state` and `ssm_state` via HAL.
    pub fn secure_clear(&mut self, device: &HalDevice) {
        device.secure_zero_f32(&mut self.conv_state);
        device.secure_zero_f32(&mut self.ssm_state);
    }

    /// Validates shape compatibility and copies `src` bit-identically into `self`.
    pub fn copy_from_state(&mut self, src: &Self) -> Result<(), InferError> {
        if self.conv_dim != src.conv_dim
            || self.conv_state_len != src.conv_state_len
            || self.nheads != src.nheads
            || self.headdim != src.headdim
            || self.d_state != src.d_state
            || self.conv_state.len() != src.conv_state.len()
            || self.ssm_state.len() != src.ssm_state.len()
        {
            return Err(InferError::InvalidArtifact(
                "Mamba2LayerState dimension mismatch during copy/restore".to_owned(),
            ));
        }
        self.conv_state.copy_from_slice(&src.conv_state);
        self.ssm_state.copy_from_slice(&src.ssm_state);
        Ok(())
    }

    /// Verifies that `self` matches the dimensions required by `dims`.
    pub(crate) fn validate_matches(&self, dims: &Mamba2Dims) -> Result<(), InferError> {
        let conv_dim = dims.conv_dim();
        let conv_state_len = dims.conv_state_len();
        let expected_conv = conv_dim.saturating_mul(conv_state_len);
        let expected_ssm = dims
            .nheads
            .saturating_mul(dims.headdim)
            .saturating_mul(dims.d_state);
        if self.conv_dim != conv_dim
            || self.conv_state_len != conv_state_len
            || self.nheads != dims.nheads
            || self.headdim != dims.headdim
            || self.d_state != dims.d_state
            || self.conv_state.len() != expected_conv
            || self.ssm_state.len() != expected_ssm
        {
            return Err(InferError::InvalidRequest(format!(
                "Mamba2LayerState shape mismatch: state=({},{},{},{},{}), layer=({},{},{},{},{})",
                self.conv_dim,
                self.conv_state_len,
                self.nheads,
                self.headdim,
                self.d_state,
                conv_dim,
                conv_state_len,
                dims.nheads,
                dims.headdim,
                dims.d_state
            )));
        }
        Ok(())
    }
}

/// Atomic shadow checkpoint of Mamba-2 recurrent & conv1d states for speculative decoding
/// rollback and Radix prefix state snapshots.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2StateShadow {
    pub pos: usize,
    pub layers: Vec<Mamba2LayerState>,
}

impl Mamba2StateShadow {
    /// Captures a bit-exact checkpoint at token position `pos` across `layers`.
    #[must_use]
    pub fn capture(pos: usize, layers: &[Mamba2LayerState]) -> Self {
        Self {
            pos,
            layers: layers.to_vec(),
        }
    }

    /// Captures a bit-exact checkpoint at token position `pos` for a single layer.
    #[must_use]
    pub fn capture_one(pos: usize, layer: &Mamba2LayerState) -> Self {
        Self {
            pos,
            layers: vec![layer.clone()],
        }
    }

    /// Restores all captured states bit-identically into `layers`.
    pub fn restore(&self, layers: &mut [Mamba2LayerState]) -> Result<(), InferError> {
        if layers.len() != self.layers.len() {
            return Err(InferError::InvalidArtifact(format!(
                "Mamba2StateShadow layer count mismatch: expected {}, got {}",
                self.layers.len(),
                layers.len()
            )));
        }
        for (dst, src) in layers.iter_mut().zip(self.layers.iter()) {
            dst.copy_from_state(src)?;
        }
        Ok(())
    }

    /// Restores a single-layer shadow checkpoint bit-identically into `layer`.
    pub fn restore_one(&self, layer: &mut Mamba2LayerState) -> Result<(), InferError> {
        let [src] = self.layers.as_slice() else {
            return Err(InferError::InvalidArtifact(format!(
                "Mamba2StateShadow::restore_one expected 1 layer, got {}",
                self.layers.len()
            )));
        };
        layer.copy_from_state(src)
    }

    /// Zeroes all captured buffers and resets `pos` to `0`.
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
        self.pos = 0;
    }

    /// Volatile zeroing of all captured buffers via HAL and resets `pos` to `0`.
    pub fn secure_clear(&mut self, device: &HalDevice) {
        for layer in &mut self.layers {
            layer.secure_clear(device);
        }
        self.pos = 0;
    }

    /// Total scalar elements stored across all captured layers.
    #[must_use]
    pub fn total_elems(&self) -> usize {
        self.layers.iter().map(Mamba2LayerState::total_elems).sum()
    }

    /// Serializes all captured layer buffers into a compact flat vector for Radix prefix caching.
    #[must_use]
    pub fn to_radix_snapshot(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.total_elems());
        for layer in &self.layers {
            out.extend_from_slice(&layer.conv_state);
            out.extend_from_slice(&layer.ssm_state);
        }
        out
    }

    /// Reconstructs a [`Mamba2StateShadow`] from a flat Radix prefix snapshot matching `template`.
    pub fn from_radix_snapshot(
        pos: usize,
        template: &[Mamba2LayerState],
        snapshot: &[f32],
    ) -> Result<Self, InferError> {
        let expected: usize = template.iter().map(Mamba2LayerState::total_elems).sum();
        if snapshot.len() != expected {
            return Err(InferError::InvalidArtifact(format!(
                "Mamba2 Radix snapshot length mismatch: expected {expected}, got {}",
                snapshot.len()
            )));
        }
        let mut layers = Vec::with_capacity(template.len());
        let mut cursor = 0usize;
        for tmpl in template {
            let mut layer = tmpl.clone();
            let conv_len = layer.conv_state.len();
            let ssm_len = layer.ssm_state.len();
            layer
                .conv_state
                .copy_from_slice(&snapshot[cursor..cursor + conv_len]);
            cursor += conv_len;
            layer
                .ssm_state
                .copy_from_slice(&snapshot[cursor..cursor + ssm_len]);
            cursor += ssm_len;
            layers.push(layer);
        }
        Ok(Self { pos, layers })
    }
}
