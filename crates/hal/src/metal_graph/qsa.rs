//! GPU QSA (Qwen4 Sparse Attention) indexer upload & validation for `MetalCausalGraph`.

use std::collections::BTreeSet;
use std::ptr;
use std::sync::{LazyLock, Mutex};

use crate::HalError;
use crate::ffi::PrismQsaLayerDescRaw;

use super::{MetalCausalGraph, MetalWeightRef};

static QSA_ATTACHED_HANDLES: LazyLock<Mutex<BTreeSet<(usize, u64)>>> =
    LazyLock::new(|| Mutex::new(BTreeSet::new()));

impl MetalCausalGraph {
    #[inline]
    fn qsa_handle_key(&self) -> (usize, u64) {
        let plugin_ptr = self.plugin.as_ref().map_or(0usize, |(_, vt)| *vt as usize);
        (plugin_ptr, self.handle)
    }

    #[inline]
    pub(super) fn mark_qsa_attached(&self) {
        if let Ok(mut guard) = QSA_ATTACHED_HANDLES.lock() {
            guard.insert(self.qsa_handle_key());
        }
    }

    #[inline]
    pub(super) fn is_qsa_attached(&self) -> bool {
        QSA_ATTACHED_HANDLES
            .lock()
            .map(|guard| guard.contains(&self.qsa_handle_key()))
            .unwrap_or(false)
    }

    #[inline]
    pub(super) fn unmark_qsa_attached(&self) {
        if let Ok(mut guard) = QSA_ATTACHED_HANDLES.lock() {
            guard.remove(&self.qsa_handle_key());
        }
    }
}

/// Descriptor passed to [`MetalCausalGraph::attach_qsa_layer`].
#[derive(Debug, Clone, Copy)]
pub struct MetalQsaLayerRef<'a> {
    pub layer_idx: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
    pub eps: f32,
    pub q_proj: MetalWeightRef<'a>,
    pub k_proj: MetalWeightRef<'a>,
    pub weights_proj: Option<MetalWeightRef<'a>>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm_weight: Option<&'a [f32]>,
    pub k_norm_bias: Option<&'a [f32]>,
}

fn validate_qsa_norm(
    norm: Option<&[f32]>,
    heads: usize,
    head_dim: usize,
    label: &str,
) -> Result<( *const f32, u32 ), HalError> {
    let Some(w) = norm else {
        return Ok((ptr::null(), 0));
    };
    if w.is_empty() {
        return Ok((ptr::null(), 0));
    }
    let full = heads.checked_mul(head_dim).ok_or_else(|| {
        HalError::InvalidArgument(format!("QSA {label} heads*head_dim overflow"))
    })?;
    if w.len() != head_dim && w.len() != full {
        return Err(HalError::InvalidArgument(format!(
            "QSA {label} length {} != {head_dim} or {full}",
            w.len()
        )));
    }
    let len_u32 = u32::try_from(w.len())
        .map_err(|_| HalError::InvalidArgument(format!("QSA {label} length overflow")))?;
    Ok((w.as_ptr(), len_u32))
}

impl MetalCausalGraph {
    /// Returns `true` if the active GPU graph backend can execute attached QSA layers natively.
    #[must_use]
    pub fn supports_qsa(&self) -> bool {
        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            return lib_opt
                .as_ref()
                .is_some_and(|lib| lib.graph_attach_qsa_layer_fn.is_some());
        }
        cfg!(target_os = "macos")
    }

    /// Attaches a GPU QSA sparse-attention indexer onto Full-Attention layer `qsa.layer_idx`.
    pub fn attach_qsa_layer(&self, qsa: MetalQsaLayerRef<'_>) -> Result<(), HalError> {
        if qsa.layer_idx >= self.num_layers {
            return Err(HalError::InvalidArgument(format!(
                "attach_qsa_layer layer_idx {} >= num_layers {}",
                qsa.layer_idx, self.num_layers
            )));
        }
        if qsa.hidden_size != self.hidden_size || qsa.hidden_size == 0 {
            return Err(HalError::InvalidArgument(format!(
                "attach_qsa_layer hidden_size {} != {}",
                qsa.hidden_size, self.hidden_size
            )));
        }
        if qsa.n_heads == 0 || qsa.kv_heads == 0 || qsa.head_dim == 0 || !qsa.eps.is_finite() || qsa.eps <= 0.0 {
            return Err(HalError::InvalidArgument(
                "attach_qsa_layer invalid heads/head_dim/eps".to_owned(),
            ));
        }
        let q_out = qsa
            .n_heads
            .checked_mul(qsa.head_dim)
            .ok_or_else(|| HalError::InvalidArgument("attach_qsa_layer q_out overflow".to_owned()))?;
        let k_out = qsa
            .kv_heads
            .checked_mul(qsa.head_dim)
            .ok_or_else(|| HalError::InvalidArgument("attach_qsa_layer k_out overflow".to_owned()))?;
        qsa.q_proj
            .validate(q_out, qsa.hidden_size, self.group_size, "qsa_q_proj")?;
        qsa.k_proj
            .validate(k_out, qsa.hidden_size, self.group_size, "qsa_k_proj")?;
        if let Some(wp) = qsa.weights_proj {
            wp.validate(qsa.n_heads, qsa.hidden_size, self.group_size, "qsa_weights_proj")?;
        }
        let (q_norm_ptr, q_norm_len) =
            validate_qsa_norm(qsa.q_norm, qsa.n_heads, qsa.head_dim, "q_norm")?;
        let (kn_w_ptr, kn_w_len) =
            validate_qsa_norm(qsa.k_norm_weight, qsa.kv_heads, qsa.head_dim, "k_norm_weight")?;
        let (kn_b_ptr, kn_b_len) =
            validate_qsa_norm(qsa.k_norm_bias, qsa.kv_heads, qsa.head_dim, "k_norm_bias")?;

        let (qw, qs, _) = qsa.q_proj.raw_parts();
        let (kw, ks, _) = qsa.k_proj.raw_parts();
        let (ww, ws, wq, has_wp) = if let Some(wp) = qsa.weights_proj {
            let (p_w, p_s, _) = wp.raw_parts();
            (p_w, p_s, wp.slot_quant_code(), 1u32)
        } else {
            (ptr::null(), ptr::null(), 0u32, 0u32)
        };
        let desc = PrismQsaLayerDescRaw {
            layer_idx: qsa.layer_idx as u32,
            hidden_size: qsa.hidden_size as u32,
            n_heads: qsa.n_heads as u32,
            kv_heads: qsa.kv_heads as u32,
            head_dim: qsa.head_dim as u32,
            budget: qsa.budget as u32,
            compress_ratio: qsa.compress_ratio.max(1) as u32,
            eps: qsa.eps,
            q_w: qw,
            q_s: qs,
            q_quant_slot: qsa.q_proj.slot_quant_code(),
            _pad_q: 0,
            k_w: kw,
            k_s: ks,
            k_quant_slot: qsa.k_proj.slot_quant_code(),
            _pad_k: 0,
            weights_w: ww,
            weights_s: ws,
            weights_quant_slot: wq,
            has_weights_proj: has_wp,
            q_norm: q_norm_ptr,
            q_norm_len,
            k_norm_weight_len: kn_w_len,
            k_norm_weight: kn_w_ptr,
            k_norm_bias: kn_b_ptr,
            k_norm_bias_len: kn_b_len,
            _pad_tail: 0,
        };

        if let Some((lib_opt, _)) = self.plugin.as_ref() {
            let attach_fn = lib_opt
                .as_ref()
                .and_then(|lib| lib.graph_attach_qsa_layer_fn)
                .ok_or_else(|| {
                    HalError::Unavailable(
                        "attach_qsa_layer missing in active GPU plugin (prism_cuda_graph_attach_qsa_layer)"
                            .to_owned(),
                    )
                })?;
            // SAFETY: Valid plugin graph handle and initialized descriptor pointing to validated slices.
            let rc = unsafe { attach_fn(self.handle, &raw const desc) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_cuda_graph_attach_qsa_layer returned {rc}"
                )));
            }
            self.mark_qsa_attached();
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: Valid Metal graph handle and initialized descriptor pointing to validated slices.
            let rc = unsafe {
                super::prism_metal_graph_attach_qsa_layer(self.handle, &raw const desc)
            };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_metal_graph_attach_qsa_layer returned {rc}"
                )));
            }
            self.mark_qsa_attached();
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = desc;
            Err(HalError::Unavailable(
                "MetalCausalGraph QSA requires macOS or CUDA GPU plugin".to_owned(),
            ))
        }
    }
}
