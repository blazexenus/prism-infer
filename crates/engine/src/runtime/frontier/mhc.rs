//! Manifold-Constrained Hyper-Connections (`mHC`):
//! - Numerically stable log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope.
//! - Multi-stream residual mixing (`read_streams`, `mix_streams_doubly_stochastic`, `write_streams`).

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::{load_linear_f32, safe_sigmoid};

/// Default number of Sinkhorn-Knopp alternating log-domain normalizations for mHC.
pub const DEFAULT_MHC_SINKHORN_ITERS: usize = 20;

const EXTREME_POS_LOGIT: f64 = 1.0e30;
const EXTREME_NEG_LOGIT: f64 = -1.0e30;

/// Configuration for [`MhcResidualBlock`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhcConfig {
    pub streams: usize,
    pub hidden_size: usize,
    pub sinkhorn_iters: usize,
    pub rms_norm_eps: f32,
}

impl MhcConfig {
    /// Builds and validates an [`MhcConfig`] from explicit dimensions.
    pub fn new(
        streams: usize,
        hidden_size: usize,
        sinkhorn_iters: usize,
        rms_norm_eps: f32,
    ) -> Result<Self, InferError> {
        if streams == 0 || hidden_size == 0 {
            return Err(InferError::InvalidRequest(
                "MhcConfig requires streams >= 1 and hidden_size >= 1".to_owned(),
            ));
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(InferError::InvalidRequest(
                "MhcConfig requires positive finite rms_norm_eps".to_owned(),
            ));
        }
        let iters = if sinkhorn_iters == 0 {
            DEFAULT_MHC_SINKHORN_ITERS
        } else {
            sinkhorn_iters
        };
        Ok(Self {
            streams,
            hidden_size,
            sinkhorn_iters: iters,
            rms_norm_eps,
        })
    }

    /// Derives [`MhcConfig`] from [`ModelArchConfig`] (`mhc_streams`, `mhc_sinkhorn_iters`).
    pub fn from_arch(arch: &ModelArchConfig) -> Result<Self, InferError> {
        Self::new(
            arch.mhc_streams,
            arch.hidden_size,
            arch.mhc_sinkhorn_iters,
            arch.rms_norm_eps,
        )
    }
}

#[inline]
fn sanitize_logit(raw: f32) -> f64 {
    if raw.is_nan() {
        0.0
    } else if raw == f32::INFINITY {
        EXTREME_POS_LOGIT
    } else if raw == f32::NEG_INFINITY {
        EXTREME_NEG_LOGIT
    } else {
        f64::from(raw)
    }
}

fn normalize_log_strided(buf: &mut [f64], start: usize, len: usize, stride: usize) {
    let mut max_v = f64::NEG_INFINITY;
    for k in 0..len {
        let v = buf[start + k * stride];
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0_f64;
    for k in 0..len {
        sum_exp += (buf[start + k * stride] - max_v).exp();
    }
    let ln_sum = sum_exp.ln();
    for k in 0..len {
        let idx = start + k * stride;
        // Subtract max_v before subtracting ln_sum so huge offsets do not swallow ln_sum.
        buf[idx] = (buf[idx] - max_v) - ln_sum;
    }
}

/// Projects an `n x n` logit matrix onto the Birkhoff polytope using log-domain Sinkhorn-Knopp.
///
/// Guarantees finite non-negative outputs in `[0.0, 1.0]` with zero `NaN`/`Inf` even for extreme
/// logits, and converges row/column sums to `1.0` (spectral norm `<= 1.0`).
#[must_use]
pub fn sinkhorn_knopp_project(logits: &[f32], n: usize, iters: usize) -> Vec<f32> {
    let Some(expected) = n.checked_mul(n) else {
        return Vec::new();
    };
    if n == 0 || logits.len() < expected {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }

    let mut log_m: Vec<f64> = logits[..expected]
        .iter()
        .map(|&v| sanitize_logit(v))
        .collect();

    if iters == 0 {
        for r in 0..n {
            normalize_log_strided(&mut log_m, r * n, n, 1);
        }
    } else {
        for _ in 0..iters {
            for r in 0..n {
                normalize_log_strided(&mut log_m, r * n, n, 1);
            }
            for c in 0..n {
                normalize_log_strided(&mut log_m, c, n, n);
            }
        }
    }

    log_m
        .into_iter()
        .map(|v| {
            let p = v.exp() as f32;
            if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 }
        })
        .collect()
}

/// Dynamic projection parameters for input-dependent mHC mixing gates.
pub struct MhcDynamicProjections {
    pub norm_weight: Vec<f32>,
    pub phi_pre: LinearLayer,
    pub phi_post: LinearLayer,
    pub phi_res: LinearLayer,
    pub alpha_pre: f32,
    pub alpha_post: f32,
    pub alpha_res: f32,
}

/// Manifold-Constrained Hyper-Connections residual block over `n` parallel streams of width `H`.
pub struct MhcResidualBlock {
    config: MhcConfig,
    b_pre: Vec<f32>,
    b_post: Vec<f32>,
    b_res: Vec<f32>,
    dynamic: Option<MhcDynamicProjections>,
}

impl MhcResidualBlock {
    /// Constructs a static-gate [`MhcResidualBlock`] from explicit `[n]`, `[n]`, and `[n*n]` biases.
    pub fn new(
        config: MhcConfig,
        b_pre: Vec<f32>,
        b_post: Vec<f32>,
        b_res: Vec<f32>,
    ) -> Result<Self, InferError> {
        let n = config.streams;
        if b_pre.len() != n || b_post.len() != n || b_res.len() != n * n {
            return Err(InferError::InvalidRequest(format!(
                "MhcResidualBlock bias dimension mismatch for streams={n}"
            )));
        }
        Ok(Self {
            config,
            b_pre,
            b_post,
            b_res,
            dynamic: None,
        })
    }

    /// Attaches dynamic RMSNorm + linear projections (`phi_pre`, `phi_post`, `phi_res`).
    pub fn with_dynamic_projections(
        mut self,
        dynamic: MhcDynamicProjections,
    ) -> Result<Self, InferError> {
        let n = self.config.streams;
        let total_dim = n * self.config.hidden_size;
        if dynamic.norm_weight.len() != total_dim {
            return Err(InferError::InvalidRequest(
                "MhcDynamicProjections norm_weight length mismatch".to_owned(),
            ));
        }
        if dynamic.phi_pre.in_dim() != total_dim
            || dynamic.phi_pre.out_dim() != n
            || dynamic.phi_post.in_dim() != total_dim
            || dynamic.phi_post.out_dim() != n
            || dynamic.phi_res.in_dim() != total_dim
            || dynamic.phi_res.out_dim() != n * n
        {
            return Err(InferError::InvalidRequest(
                "MhcDynamicProjections linear shape mismatch".to_owned(),
            ));
        }
        self.dynamic = Some(dynamic);
        Ok(self)
    }

    /// Creates a near-identity initialization (`H_res ~= I`, uniform `read_streams` & `write_streams`).
    pub fn identity(config: MhcConfig) -> Result<Self, InferError> {
        let n = config.streams;
        let mut b_res = vec![-8.0_f32; n * n];
        for i in 0..n {
            b_res[i * n + i] = 8.0;
        }
        Self::new(config, vec![0.0_f32; n], vec![0.0_f32; n], b_res)
    }

    /// Attempts to load an [`MhcResidualBlock`] under `prefix` from [`SafeTensorsStore`].
    pub fn try_load(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        prefix: &str,
        quant: QuantizationMode,
    ) -> Result<Option<Self>, InferError> {
        let res_name = format!("{prefix}.b_res");
        if !store.contains(&res_name) {
            return Ok(None);
        }
        Self::load(store, device, arch, prefix, quant).map(Some)
    }

    /// Loads an [`MhcResidualBlock`] under `prefix` from [`SafeTensorsStore`].
    pub fn load(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        prefix: &str,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        let config = MhcConfig::from_arch(arch)?;
        let (_, b_pre) = store.read_f32(&format!("{prefix}.b_pre"))?;
        let (_, b_post) = store.read_f32(&format!("{prefix}.b_post"))?;
        let (_, b_res) = store.read_f32(&format!("{prefix}.b_res"))?;
        let block = Self::new(config, b_pre, b_post, b_res)?;

        let norm_name = format!("{prefix}.norm.weight");
        if !store.contains(&norm_name) {
            return Ok(block);
        }
        let (_, norm_weight) = store.read_f32(&norm_name)?;
        let phi_pre = load_linear_f32(store, device, &format!("{prefix}.phi_pre"), quant)?;
        let phi_post = load_linear_f32(store, device, &format!("{prefix}.phi_post"), quant)?;
        let phi_res = load_linear_f32(store, device, &format!("{prefix}.phi_res"), quant)?;
        let alpha_pre = read_scalar_or_default(store, &format!("{prefix}.alpha_pre"), 1.0)?;
        let alpha_post = read_scalar_or_default(store, &format!("{prefix}.alpha_post"), 1.0)?;
        let alpha_res = read_scalar_or_default(store, &format!("{prefix}.alpha_res"), 1.0)?;
        block.with_dynamic_projections(MhcDynamicProjections {
            norm_weight,
            phi_pre,
            phi_post,
            phi_res,
            alpha_pre,
            alpha_post,
            alpha_res,
        })
    }

    #[must_use]
    pub const fn config(&self) -> MhcConfig {
        self.config
    }

    fn validate_streams(&self, streams: &[f32]) -> Result<(), InferError> {
        let expected = self.config.streams * self.config.hidden_size;
        if streams.len() != expected {
            return Err(InferError::InvalidRequest(format!(
                "mHC streams len {} != expected {expected}",
                streams.len()
            )));
        }
        Ok(())
    }

    fn compute_dynamic_gate(
        &self,
        device: &HalDevice,
        streams: &[f32],
        proj: &LinearLayer,
        alpha: f32,
        base: &[f32],
    ) -> Result<Vec<f32>, InferError> {
        let Some(dyn_proj) = &self.dynamic else {
            return Ok(base.to_vec());
        };
        let mut normed = vec![0.0_f32; streams.len()];
        device.rmsnorm_f32(streams, &dyn_proj.norm_weight, self.config.rms_norm_eps, &mut normed)?;
        let mut out = vec![0.0_f32; base.len()];
        proj.forward_vec(device, &normed, &mut out)?;
        for (dst, &b) in out.iter_mut().zip(base.iter()) {
            *dst = *dst * alpha + b;
        }
        Ok(out)
    }

    /// Aggregates `streams[n, H]` into a single hidden state `out_hidden[H]` using `H_pre`.
    pub fn read_streams(
        &self,
        device: &HalDevice,
        streams: &[f32],
        out_hidden: &mut [f32],
    ) -> Result<(), InferError> {
        self.validate_streams(streams)?;
        let h = self.config.hidden_size;
        if out_hidden.len() != h {
            return Err(InferError::InvalidRequest(format!(
                "mHC out_hidden len {} != {h}",
                out_hidden.len()
            )));
        }
        let logits = match &self.dynamic {
            Some(dyn_proj) => {
                self.compute_dynamic_gate(device, streams, &dyn_proj.phi_pre, dyn_proj.alpha_pre, &self.b_pre)?
            }
            None => self.b_pre.clone(),
        };
        out_hidden.fill(0.0);
        for (s, &logit) in logits.iter().enumerate() {
            let w = safe_sigmoid(logit);
            let src = &streams[s * h..(s + 1) * h];
            for (dst, &val) in out_hidden.iter_mut().zip(src.iter()) {
                *dst += w * val;
            }
        }
        Ok(())
    }

    /// Computes the `n x n` Birkhoff-projected doubly-stochastic mixing matrix `H_res`.
    pub fn mixing_matrix(
        &self,
        device: &HalDevice,
        streams: &[f32],
    ) -> Result<Vec<f32>, InferError> {
        self.validate_streams(streams)?;
        let logits = match &self.dynamic {
            Some(dyn_proj) => {
                self.compute_dynamic_gate(device, streams, &dyn_proj.phi_res, dyn_proj.alpha_res, &self.b_res)?
            }
            None => self.b_res.clone(),
        };
        Ok(sinkhorn_knopp_project(
            &logits,
            self.config.streams,
            self.config.sinkhorn_iters,
        ))
    }

    /// Mixes `streams[n, H]` via doubly-stochastic `H_res` into `mixed_out[n, H]`.
    pub fn mix_streams_doubly_stochastic(
        &self,
        device: &HalDevice,
        streams: &[f32],
        mixed_out: &mut [f32],
    ) -> Result<(), InferError> {
        self.validate_streams(streams)?;
        self.validate_streams(mixed_out)?;
        let h_res = self.mixing_matrix(device, streams)?;
        let n = self.config.streams;
        let h = self.config.hidden_size;
        mixed_out.fill(0.0);
        for i in 0..n {
            let dst = &mut mixed_out[i * h..(i + 1) * h];
            for j in 0..n {
                let weight = h_res[i * n + j];
                let src = &streams[j * h..(j + 1) * h];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += weight * s;
                }
            }
        }
        Ok(())
    }

    /// Injects `block_out[H]` into `streams[n, H]` scaled by constrained `H_post = 2 * sigmoid(...)`.
    pub fn write_streams(
        &self,
        device: &HalDevice,
        block_out: &[f32],
        streams: &mut [f32],
    ) -> Result<(), InferError> {
        let h = self.config.hidden_size;
        if block_out.len() != h {
            return Err(InferError::InvalidRequest(format!(
                "mHC block_out len {} != {h}",
                block_out.len()
            )));
        }
        self.validate_streams(streams)?;
        let logits = match &self.dynamic {
            Some(dyn_proj) => {
                self.compute_dynamic_gate(device, streams, &dyn_proj.phi_post, dyn_proj.alpha_post, &self.b_post)?
            }
            None => self.b_post.clone(),
        };
        for (s, &logit) in logits.iter().enumerate() {
            let w = 2.0 * safe_sigmoid(logit);
            let dst = &mut streams[s * h..(s + 1) * h];
            for (d, &b) in dst.iter_mut().zip(block_out.iter()) {
                *d += w * b;
            }
        }
        Ok(())
    }
}

fn read_scalar_or_default(
    store: &SafeTensorsStore,
    name: &str,
    default: f32,
) -> Result<f32, InferError> {
    if !store.contains(name) {
        return Ok(default);
    }
    let (_, vals) = store.read_f32(name)?;
    Ok(vals.first().copied().unwrap_or(default))
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_protocol::AccelBackend;

    fn assert_doubly_stochastic(mat: &[f32], n: usize, tol: f32) {
        for &v in mat {
            assert!(v.is_finite() && (0.0..=1.0).contains(&v), "invalid entry {v}");
        }
        for r in 0..n {
            let row_sum: f32 = mat[r * n..(r + 1) * n].iter().sum();
            assert!(
                (row_sum - 1.0).abs() <= tol,
                "row {r} sum {row_sum} deviates from 1.0 by more than {tol}"
            );
        }
        for c in 0..n {
            let col_sum: f32 = (0..n).map(|r| mat[r * n + c]).sum();
            assert!(
                (col_sum - 1.0).abs() <= tol,
                "col {c} sum {col_sum} deviates from 1.0 by more than {tol}"
            );
        }
    }

    fn estimate_spectral_norm(mat: &[f32], n: usize) -> f32 {
        let mut x = vec![1.0_f64 / (n as f64).sqrt(); n];
        let mut y = vec![0.0_f64; n];
        let mut z = vec![0.0_f64; n];
        for _ in 0..40 {
            y.fill(0.0);
            for r in 0..n {
                for c in 0..n {
                    y[r] += f64::from(mat[r * n + c]) * x[c];
                }
            }
            z.fill(0.0);
            for r in 0..n {
                for c in 0..n {
                    z[c] += f64::from(mat[r * n + c]) * y[r];
                }
            }
            let norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm <= 0.0 {
                return 0.0;
            }
            for (dst, &val) in x.iter_mut().zip(z.iter()) {
                *dst = val / norm;
            }
        }
        y.fill(0.0);
        for r in 0..n {
            for c in 0..n {
                y[r] += f64::from(mat[r * n + c]) * x[c];
            }
        }
        y.iter().map(|v| v * v).sum::<f64>().sqrt() as f32
    }

    #[test]
    fn sinkhorn_knopp_satisfies_birkhoff_and_spectral_norm() {
        let logits = [
            2.1_f32, -0.7, 1.3, -1.9,
            -0.5, 3.2, 0.1, 0.8,
            1.4, 0.3, -2.2, 1.9,
            -1.1, 1.7, 0.9, -0.4,
        ];
        let mat = sinkhorn_knopp_project(&logits, 4, DEFAULT_MHC_SINKHORN_ITERS);
        assert_eq!(mat.len(), 16);
        assert_doubly_stochastic(&mat, 4, 1e-5);
        let sigma_max = estimate_spectral_norm(&mat, 4);
        assert!(sigma_max <= 1.0 + 1e-5, "spectral norm {sigma_max} > 1.0");
    }

    #[test]
    fn sinkhorn_knopp_extreme_logits_never_produce_nan_or_inf() {
        let extreme_cases: [&[f32]; 4] = [
            &[1e30, 1e30, 1e30, 1e30],
            &[-1e30, -1e30, -1e30, -1e30],
            &[f32::MAX, f32::MIN, f32::INFINITY, f32::NEG_INFINITY],
            &[f32::NAN, 1000.0, -1000.0, 0.0],
        ];
        for case in extreme_cases {
            let proj = sinkhorn_knopp_project(case, 2, 20);
            assert_eq!(proj.len(), 4);
            assert!(proj.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        }
        let uniform = sinkhorn_knopp_project(&[1e30, 1e30, 1e30, 1e30], 2, 20);
        assert_doubly_stochastic(&uniform, 2, 1e-5);
    }

    #[test]
    fn mhc_residual_block_mixes_and_updates_streams() -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cfg = MhcConfig::new(4, 3, 20, 1e-6)?;
        let block = MhcResidualBlock::identity(cfg)?;
        let streams = vec![
            1.0_f32, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,
            10.0, 11.0, 12.0,
        ];
        let mut hidden = vec![0.0_f32; 3];
        block.read_streams(&dev, &streams, &mut hidden)?;
        assert!(hidden.iter().all(|v| v.is_finite() && *v > 0.0));

        let mut mixed = vec![0.0_f32; 12];
        block.mix_streams_doubly_stochastic(&dev, &streams, &mut mixed)?;
        for d in 0..3 {
            let in_sum: f32 = (0..4).map(|s| streams[s * 3 + d]).sum();
            let out_sum: f32 = (0..4).map(|s| mixed[s * 3 + d]).sum();
            assert!((in_sum - out_sum).abs() < 1e-4, "birkhoff mixing must conserve stream sum");
        }
        let block_out = vec![0.5_f32, -0.25, 1.0];
        block.write_streams(&dev, &block_out, &mut mixed)?;
        assert!(mixed.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
