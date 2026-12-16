//! Mamba-2 Structured State Space Duality (SSD) decode and chunked prefill kernels.

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::runtime::linear::LinearLayer;

use super::state::Mamba2LayerState;

const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;
const DT_PRE_MIN: f32 = -80.0;
const DT_MAX: f32 = 80.0;
const DECAY_LOG_MIN: f32 = -80.0;
const PREFILL_CHUNK_SIZE: usize = 64;

/// Structural dimensions and normalization hyperparameters for a Mamba-2 SSD layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mamba2Dims {
    pub hidden_size: usize,
    pub nheads: usize,
    pub headdim: usize,
    pub d_state: usize,
    pub ngroups: usize,
    pub d_conv: usize,
    pub expand: usize,
    pub rms_norm_eps: f32,
    pub norm_before_gate: bool,
}

impl Mamba2Dims {
    /// Expanded inner projection width (`nheads * headdim`).
    #[must_use]
    pub const fn d_inner(&self) -> usize {
        self.nheads * self.headdim
    }

    /// Width of the concatenated `(x, B, C)` causal `conv1d` stream (`d_inner + 2 * ngroups * d_state`).
    #[must_use]
    pub const fn conv_dim(&self) -> usize {
        self.d_inner() + 2 * self.ngroups * self.d_state
    }

    /// Output width of `in_proj` (`z + x + B + C + dt`).
    #[must_use]
    pub const fn in_proj_dim(&self) -> usize {
        2 * self.d_inner() + 2 * self.ngroups * self.d_state + self.nheads
    }

    /// Rolling conv1d history length (`d_conv.saturating_sub(1)`).
    #[must_use]
    pub const fn conv_state_len(&self) -> usize {
        self.d_conv.saturating_sub(1)
    }

    /// Number of SSD heads sharing each `(B, C)` group.
    #[must_use]
    pub const fn heads_per_group(&self) -> usize {
        match self.nheads.checked_div(self.ngroups) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Channel width of each RMSNorm group (`d_inner / ngroups`).
    #[must_use]
    pub const fn group_size(&self) -> usize {
        match self.d_inner().checked_div(self.ngroups) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Validates all structural invariants before state allocation or execution.
    pub fn validate(&self) -> Result<(), InferError> {
        if self.hidden_size == 0
            || self.nheads == 0
            || self.headdim == 0
            || self.d_state == 0
            || self.ngroups == 0
        {
            return Err(InferError::InvalidArtifact(
                "Mamba2Dims dimensions (hidden_size/nheads/headdim/d_state/ngroups) must be > 0"
                    .to_owned(),
            ));
        }
        if !self.nheads.is_multiple_of(self.ngroups) {
            return Err(InferError::InvalidArtifact(format!(
                "Mamba2Dims nheads ({}) must be divisible by ngroups ({})",
                self.nheads, self.ngroups
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(InferError::InvalidArtifact(format!(
                "Mamba2Dims rms_norm_eps ({}) must be positive finite",
                self.rms_norm_eps
            )));
        }
        Ok(())
    }
}

/// Reusable workspace buffers for zero-allocation steady-state decode and chunked prefill.
#[derive(Debug, Clone, Default)]
pub struct Mamba2Scratch {
    pub proj: Vec<f32>,
    pub conv_out: Vec<f32>,
    pub y: Vec<f32>,
    pub norm_out: Vec<f32>,
}

impl Mamba2Scratch {
    /// Allocates scratch space sized for `dims` with single-token decode capacity.
    #[must_use]
    pub fn for_dims(dims: &Mamba2Dims) -> Self {
        let mut s = Self::default();
        s.ensure_capacity(dims, 1);
        s
    }

    fn ensure_capacity(&mut self, dims: &Mamba2Dims, chunk_len: usize) {
        let proj_need = chunk_len.saturating_mul(dims.in_proj_dim());
        let conv_need = dims.conv_dim();
        let inner_need = dims.d_inner();
        let norm_need = chunk_len.saturating_mul(dims.d_inner());
        if self.proj.len() < proj_need {
            self.proj.resize(proj_need, 0.0);
        }
        if self.conv_out.len() < conv_need {
            self.conv_out.resize(conv_need, 0.0);
        }
        if self.y.len() < inner_need {
            self.y.resize(inner_need, 0.0);
        }
        if self.norm_out.len() < norm_need {
            self.norm_out.resize(norm_need, 0.0);
        }
    }
}

/// Executable Mamba-2 Structured State Space Duality (SSD) mixer layer.
#[derive(Debug)]
pub struct Mamba2Layer {
    pub dims: Mamba2Dims,
    pub in_proj: LinearLayer,
    pub conv1d_weight: Vec<f32>,
    pub conv1d_bias: Option<Vec<f32>>,
    /// Continuous-time decay vector `A = -exp(A_log)` of length `nheads` (strictly `<= 0.0`).
    pub a: Vec<f32>,
    /// Skip connection parameter `D` (`[nheads]` or `[d_inner]`).
    pub d: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm_weight: Vec<f32>,
    pub out_proj: LinearLayer,
}

#[inline]
fn safe_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn safe_silu(x: f32) -> f32 {
    x * safe_sigmoid(x)
}

#[inline]
fn safe_softplus_clamped(raw: f32, bias: f32) -> f32 {
    let x = (raw + bias).clamp(DT_PRE_MIN, DT_MAX);
    let sp = if x > SOFTPLUS_LINEAR_THRESHOLD {
        x
    } else if x < -SOFTPLUS_LINEAR_THRESHOLD {
        x.exp()
    } else {
        x.exp().ln_1p()
    };
    sp.clamp(0.0, DT_MAX)
}

struct TokenWork<'a> {
    conv_out: &'a mut [f32],
    y_buf: &'a mut [f32],
}

impl Mamba2Layer {
    /// Allocates a new zero-initialized [`Mamba2LayerState`] matching this layer's dimensions.
    pub fn new_state(&self) -> Result<Mamba2LayerState, InferError> {
        Mamba2LayerState::from_dims(&self.dims)
    }

    /// Executes a single-token Mamba-2 SSD decode step (`x_in[hidden_size] -> out[hidden_size]`).
    pub fn forward_decode(
        &self,
        device: &HalDevice,
        x_in: &[f32],
        state: &mut Mamba2LayerState,
        scratch: &mut Mamba2Scratch,
        out: &mut [f32],
    ) -> Result<(), InferError> {
        let h = self.dims.hidden_size;
        if x_in.len() != h || out.len() != h {
            return Err(InferError::InvalidRequest(format!(
                "Mamba2Layer::forward_decode dim mismatch: expected {h}, got in={} out={}",
                x_in.len(),
                out.len()
            )));
        }
        self.dims.validate()?;
        state.validate_matches(&self.dims)?;

        let in_proj_dim = self.dims.in_proj_dim();
        let d_inner = self.dims.d_inner();
        scratch.ensure_capacity(&self.dims, 1);

        self.in_proj
            .forward_vec(device, x_in, &mut scratch.proj[..in_proj_dim])?;

        let mut work = TokenWork {
            conv_out: &mut scratch.conv_out[..self.dims.conv_dim()],
            y_buf: &mut scratch.y[..d_inner],
        };
        self.run_token_ssd(
            device,
            &scratch.proj[..in_proj_dim],
            state,
            &mut work,
            &mut scratch.norm_out[..d_inner],
        )?;

        self.out_proj
            .forward_vec(device, &scratch.norm_out[..d_inner], out)?;
        Ok(())
    }

    /// Executes multi-token chunked prefill (`x_seq[seq_len * hidden_size] -> out_seq[...]`),
    /// updating `state` in-place equivalently to token-by-token [`Self::forward_decode`].
    pub fn forward_prefill(
        &self,
        device: &HalDevice,
        x_seq: &[f32],
        seq_len: usize,
        state: &mut Mamba2LayerState,
        scratch: &mut Mamba2Scratch,
        out_seq: &mut [f32],
    ) -> Result<(), InferError> {
        if seq_len == 0 {
            return Ok(());
        }
        let h = self.dims.hidden_size;
        let expected = seq_len.checked_mul(h).ok_or_else(|| {
            InferError::InvalidRequest("Mamba2Layer::forward_prefill length overflow".to_owned())
        })?;
        if x_seq.len() != expected || out_seq.len() != expected {
            return Err(InferError::InvalidRequest(format!(
                "Mamba2Layer::forward_prefill dim mismatch: expected {expected}, got in={} out={}",
                x_seq.len(),
                out_seq.len()
            )));
        }
        self.dims.validate()?;
        state.validate_matches(&self.dims)?;

        let chunk_cap = seq_len.min(PREFILL_CHUNK_SIZE);
        scratch.ensure_capacity(&self.dims, chunk_cap);
        let in_proj_dim = self.dims.in_proj_dim();
        let conv_dim = self.dims.conv_dim();
        let d_inner = self.dims.d_inner();

        let mut start = 0usize;
        while start < seq_len {
            let chunk_len = (seq_len - start).min(PREFILL_CHUNK_SIZE);
            let x_chunk = &x_seq[start * h..(start + chunk_len) * h];
            let proj_chunk = &mut scratch.proj[..chunk_len * in_proj_dim];
            self.in_proj
                .forward_batch(device, chunk_len, x_chunk, proj_chunk)?;

            for t in 0..chunk_len {
                let proj_t = &proj_chunk[t * in_proj_dim..(t + 1) * in_proj_dim];
                let norm_t = &mut scratch.norm_out[t * d_inner..(t + 1) * d_inner];
                let mut work = TokenWork {
                    conv_out: &mut scratch.conv_out[..conv_dim],
                    y_buf: &mut scratch.y[..d_inner],
                };
                self.run_token_ssd(device, proj_t, state, &mut work, norm_t)?;
            }

            let out_chunk = &mut out_seq[start * h..(start + chunk_len) * h];
            self.out_proj.forward_batch(
                device,
                chunk_len,
                &scratch.norm_out[..chunk_len * d_inner],
                out_chunk,
            )?;
            start += chunk_len;
        }
        Ok(())
    }

    fn run_token_ssd(
        &self,
        device: &HalDevice,
        proj_t: &[f32],
        state: &mut Mamba2LayerState,
        work: &mut TokenWork<'_>,
        norm_out_t: &mut [f32],
    ) -> Result<(), InferError> {
        let d_inner = self.dims.d_inner();
        let conv_dim = self.dims.conv_dim();
        let nheads = self.dims.nheads;

        let z = &proj_t[..d_inner];
        let xbc = &proj_t[d_inner..d_inner + conv_dim];
        let dt_raw = &proj_t[d_inner + conv_dim..d_inner + conv_dim + nheads];

        self.apply_causal_conv1d_silu(xbc, state, work.conv_out);
        self.apply_ssd_recurrence(work.conv_out, dt_raw, state, work.y_buf);
        self.apply_gated_grouped_rmsnorm(device, work.y_buf, z, norm_out_t)
    }

    fn apply_causal_conv1d_silu(
        &self,
        xbc: &[f32],
        state: &mut Mamba2LayerState,
        conv_out: &mut [f32],
    ) {
        let conv_dim = self.dims.conv_dim();
        let d_conv = self.dims.d_conv;
        let state_len = self.dims.conv_state_len();

        for c in 0..conv_dim {
            let x_new = xbc[c];
            let mut sum = if d_conv == 0 {
                x_new
            } else {
                let w = &self.conv1d_weight[c * d_conv..(c + 1) * d_conv];
                if state_len == 0 {
                    x_new * w[0]
                } else {
                    let st = &mut state.conv_state[c * state_len..(c + 1) * state_len];
                    let mut acc = x_new * w[state_len];
                    for t in 0..state_len {
                        acc += st[t] * w[t];
                    }
                    st.copy_within(1..state_len, 0);
                    st[state_len - 1] = x_new;
                    acc
                }
            };
            if let Some(bias) = &self.conv1d_bias {
                sum += bias[c];
            }
            conv_out[c] = safe_silu(sum);
        }
    }

    fn apply_ssd_recurrence(
        &self,
        conv_out: &[f32],
        dt_raw: &[f32],
        state: &mut Mamba2LayerState,
        y_out: &mut [f32],
    ) {
        let d_inner = self.dims.d_inner();
        let nheads = self.dims.nheads;
        let headdim = self.dims.headdim;
        let d_state = self.dims.d_state;
        let ng_dstate = self.dims.ngroups * d_state;
        let heads_per_group = self.dims.heads_per_group().max(1);
        let d_is_per_head = self.d.len() == nheads;

        let x_conv = &conv_out[..d_inner];
        let b_conv = &conv_out[d_inner..d_inner + ng_dstate];
        let c_conv = &conv_out[d_inner + ng_dstate..d_inner + 2 * ng_dstate];

        for (h, &dt_in) in dt_raw.iter().enumerate().take(nheads) {
            let g = h / heads_per_group;
            let b_vec = &b_conv[g * d_state..(g + 1) * d_state];
            let c_vec = &c_conv[g * d_state..(g + 1) * d_state];
            let dt = safe_softplus_clamped(dt_in, self.dt_bias[h]);
            let da = (dt * self.a[h]).clamp(DECAY_LOG_MIN, 0.0).exp();

            for p in 0..headdim {
                let ch = h * headdim + p;
                let x_hp = x_conv[ch];
                let d_hp = if d_is_per_head { self.d[h] } else { self.d[ch] };
                let s_row = &mut state.ssm_state[ch * d_state..(ch + 1) * d_state];
                let mut y_hp = d_hp * x_hp;
                let dt_x = dt * x_hp;
                for n in 0..d_state {
                    let h_new = da * s_row[n] + dt_x * b_vec[n];
                    s_row[n] = h_new;
                    y_hp += c_vec[n] * h_new;
                }
                y_out[ch] = y_hp;
            }
        }
    }

    fn apply_gated_grouped_rmsnorm(
        &self,
        device: &HalDevice,
        y_buf: &mut [f32],
        z: &[f32],
        norm_out: &mut [f32],
    ) -> Result<(), InferError> {
        let ngroups = self.dims.ngroups;
        let group_size = self.dims.group_size();
        let shared_group_w = self.norm_weight.len() == group_size;

        if !self.dims.norm_before_gate {
            for (yv, &zv) in y_buf.iter_mut().zip(z.iter()) {
                *yv *= safe_silu(zv);
            }
        }

        for g in 0..ngroups {
            let s = g * group_size;
            let e = s + group_size;
            let w_slice = if shared_group_w {
                &self.norm_weight
            } else {
                &self.norm_weight[s..e]
            };
            device.rmsnorm_f32(
                &y_buf[s..e],
                w_slice,
                self.dims.rms_norm_eps,
                &mut norm_out[s..e],
            )?;
        }

        if self.dims.norm_before_gate {
            for (ov, &zv) in norm_out.iter_mut().zip(z.iter()) {
                *ov *= safe_silu(zv);
            }
        }
        Ok(())
    }
}
