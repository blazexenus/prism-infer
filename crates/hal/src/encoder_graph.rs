//! Safe Rust wrapper over the GPU-resident Bidirectional Encoder Graph
//! (`metal_encoder_graph.m` on macOS Metal + `cuda_encoder_graph.cuh` on CUDA plugins).

use std::ptr;
use std::sync::Arc;

use crate::ffi::{
    LoadedHalVTable, PRISM_HAL_ABI_VERSION, PrismEncoderGraphVTableRaw, PrismEncoderLayerDescRaw,
    PrismEncoderModelDescRaw,
};
use crate::{HalDevice, HalError};

/// Bidirectional encoder architecture variant (`prism_hal_encoder_graph.h`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderArchKind {
    Bert = 0,
    ModernBert = 1,
}

/// Output pooling mode for `GpuEncoderGraph::forward_batch`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderPoolMode {
    /// Mean pooling over each sequence's tokens + optional Matryoshka truncation + L2 normalization.
    MeanL2 = 0,
    /// Extract token 0 hidden state (`[CLS]`) for each sequence.
    Cls = 1,
    /// Return raw hidden states `[total_tokens, hidden_size]`.
    RawAll = 2,
}

/// Borrowed host model weights uploaded once into GPU-resident FP16/FP32 buffers.
#[derive(Debug, Clone, Copy)]
pub struct EncoderGraphConfig<'a> {
    pub arch_kind: EncoderArchKind,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_pos: usize,
    pub pos_offset: usize,
    pub type_vocab_size: usize,
    pub eps: f32,
    pub word_emb: &'a [f32],
    pub pos_emb: Option<&'a [f32]>,
    pub type_emb: Option<&'a [f32]>,
    pub emb_ln_w: &'a [f32],
    pub emb_ln_b: Option<&'a [f32]>,
    pub final_ln_w: Option<&'a [f32]>,
    pub final_ln_b: Option<&'a [f32]>,
}

/// Borrowed host weights for a single encoder transformer layer.
#[derive(Debug, Clone, Copy)]
pub struct EncoderLayerRef<'a> {
    pub is_global: bool,
    pub sliding_window: u32,
    pub inter_dim: usize,
    pub rope_theta: f32,
    pub attn_norm_w: Option<&'a [f32]>,
    pub attn_norm_b: Option<&'a [f32]>,
    pub qkv_w: &'a [f32],
    pub qkv_b: Option<&'a [f32]>,
    pub o_w: &'a [f32],
    pub o_b: Option<&'a [f32]>,
    pub attn_out_ln_w: Option<&'a [f32]>,
    pub attn_out_ln_b: Option<&'a [f32]>,
    pub mlp_norm_w: Option<&'a [f32]>,
    pub mlp_norm_b: Option<&'a [f32]>,
    pub ffn1_w: &'a [f32],
    pub ffn1_b: Option<&'a [f32]>,
    pub ffn2_w: &'a [f32],
    pub ffn2_b: Option<&'a [f32]>,
    pub ffn_out_ln_w: Option<&'a [f32]>,
    pub ffn_out_ln_b: Option<&'a [f32]>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PrismEncoderModelDescExtRaw {
    base: PrismEncoderModelDescRaw,
    pos_offset: u32,
}

/// RAII handle to a GPU-resident bidirectional encoder graph.
pub struct GpuEncoderGraph {
    vtable_keep_alive: Arc<LoadedHalVTable>,
    vt: *const PrismEncoderGraphVTableRaw,
    handle: u64,
    hidden_size: usize,
}

// SAFETY: The underlying Metal/CUDA encoder graph serializes `forward_batch` internally via
// per-model mutexes and owns immutable GPU-resident weight buffers until `Drop`.
unsafe impl Send for GpuEncoderGraph {}
unsafe impl Sync for GpuEncoderGraph {}

impl std::fmt::Debug for GpuEncoderGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuEncoderGraph")
            .field("handle", &self.handle)
            .field("hidden_size", &self.hidden_size)
            .finish()
    }
}

impl Drop for GpuEncoderGraph {
    fn drop(&mut self) {
        if self.handle != 0 {
            let destroy_fn = unsafe { (*self.vt).destroy };
            if let Some(f) = destroy_fn {
                unsafe { f(self.handle) };
            }
            self.handle = 0;
        }
    }
}

fn check_len(actual: usize, expected: usize, label: &str) -> Result<(), HalError> {
    if actual < expected {
        return Err(HalError::InvalidArgument(format!(
            "encoder graph {label} len {actual} < expected {expected}"
        )));
    }
    Ok(())
}

fn opt_ptr(slice: Option<&[f32]>, expected: usize, label: &str) -> Result<*const f32, HalError> {
    match slice {
        Some(s) => {
            check_len(s.len(), expected, label)?;
            Ok(s.as_ptr())
        }
        None => Ok(ptr::null()),
    }
}

fn to_u32(v: usize, label: &str) -> Result<u32, HalError> {
    u32::try_from(v)
        .map_err(|_| HalError::InvalidArgument(format!("encoder graph {label} overflows u32: {v}")))
}

impl GpuEncoderGraph {
    /// Uploads all model weights onto the GPU (FP16 weights + FP32 norms/biases) and builds
    /// a resident bidirectional encoder graph.
    pub fn create(
        device: &HalDevice,
        cfg: &EncoderGraphConfig<'_>,
        layers: &[EncoderLayerRef<'_>],
    ) -> Result<Self, HalError> {
        let Some((keep_alive, vt_ptr)) = device.encoder_graph_vtable() else {
            return Err(HalError::Unavailable(
                "active HAL backend does not export prism_hal_encoder_graph_vtable".to_owned(),
            ));
        };

        if cfg.vocab_size == 0
            || cfg.hidden_size == 0
            || cfg.num_layers == 0
            || cfg.num_q_heads == 0
            || cfg.num_kv_heads == 0
            || cfg.head_dim == 0
            || cfg.head_dim > 512
            || !cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads)
            || layers.len() != cfg.num_layers
        {
            return Err(HalError::InvalidArgument(
                "invalid encoder graph dimensions or layer count".to_owned(),
            ));
        }
        let h = cfg.hidden_size;
        let q_dim = cfg
            .num_q_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| HalError::InvalidArgument("q_dim overflow".to_owned()))?;
        let kv_dim = cfg
            .num_kv_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| HalError::InvalidArgument("kv_dim overflow".to_owned()))?;
        let qkv_dim = q_dim + 2 * kv_dim;

        check_len(
            cfg.word_emb.len(),
            cfg.vocab_size.saturating_mul(h),
            "word_emb",
        )?;
        check_len(cfg.emb_ln_w.len(), h, "emb_ln_w")?;
        let emb_ln_b_ptr = opt_ptr(cfg.emb_ln_b, h, "emb_ln_b")?;

        let (pos_ptr, type_ptr, final_w_ptr, final_b_ptr) = match cfg.arch_kind {
            EncoderArchKind::Bert => {
                if cfg.max_pos == 0 {
                    return Err(HalError::InvalidArgument(
                        "BERT encoder graph requires max_pos > 0".to_owned(),
                    ));
                }
                let p = cfg.pos_emb.ok_or_else(|| {
                    HalError::InvalidArgument("BERT encoder graph requires pos_emb".to_owned())
                })?;
                check_len(p.len(), cfg.max_pos.saturating_mul(h), "pos_emb")?;
                let tp = match cfg.type_emb {
                    Some(te) if cfg.type_vocab_size > 0 => {
                        check_len(te.len(), cfg.type_vocab_size.saturating_mul(h), "type_emb")?;
                        te.as_ptr()
                    }
                    _ => ptr::null(),
                };
                (p.as_ptr(), tp, ptr::null(), ptr::null())
            }
            EncoderArchKind::ModernBert => {
                if !cfg.head_dim.is_multiple_of(2) {
                    return Err(HalError::InvalidArgument(
                        "ModernBERT encoder graph requires even head_dim".to_owned(),
                    ));
                }
                let fw = cfg.final_ln_w.ok_or_else(|| {
                    HalError::InvalidArgument(
                        "ModernBERT encoder graph requires final_ln_w".to_owned(),
                    )
                })?;
                check_len(fw.len(), h, "final_ln_w")?;
                let fb = opt_ptr(cfg.final_ln_b, h, "final_ln_b")?;
                (ptr::null(), ptr::null(), fw.as_ptr(), fb)
            }
        };

        let mut raw_layers = Vec::with_capacity(layers.len());
        for (idx, layer) in layers.iter().enumerate() {
            if layer.inter_dim == 0 {
                return Err(HalError::InvalidArgument(format!(
                    "encoder layer {idx} inter_dim must be > 0"
                )));
            }
            if cfg.arch_kind == EncoderArchKind::ModernBert && idx > 0 && layer.attn_norm_w.is_none()
            {
                return Err(HalError::InvalidArgument(format!(
                    "ModernBERT layer {idx} requires attn_norm_w"
                )));
            }
            if cfg.arch_kind == EncoderArchKind::Bert
                && (layer.attn_out_ln_w.is_none() || layer.ffn_out_ln_w.is_none())
            {
                return Err(HalError::InvalidArgument(format!(
                    "BERT layer {idx} requires attn_out_ln_w and ffn_out_ln_w"
                )));
            }
            if cfg.arch_kind == EncoderArchKind::ModernBert && layer.mlp_norm_w.is_none() {
                return Err(HalError::InvalidArgument(format!(
                    "ModernBERT layer {idx} requires mlp_norm_w"
                )));
            }
            let ffn1_out = match cfg.arch_kind {
                EncoderArchKind::Bert => layer.inter_dim,
                EncoderArchKind::ModernBert => layer.inter_dim.saturating_mul(2),
            };
            check_len(layer.qkv_w.len(), qkv_dim.saturating_mul(h), "qkv_w")?;
            check_len(layer.o_w.len(), h.saturating_mul(q_dim), "o_w")?;
            check_len(layer.ffn1_w.len(), ffn1_out.saturating_mul(h), "ffn1_w")?;
            check_len(
                layer.ffn2_w.len(),
                h.saturating_mul(layer.inter_dim),
                "ffn2_w",
            )?;

            raw_layers.push(PrismEncoderLayerDescRaw {
                struct_size: std::mem::size_of::<PrismEncoderLayerDescRaw>() as u32,
                is_global: u32::from(layer.is_global),
                sliding_window: layer.sliding_window,
                inter_dim: to_u32(layer.inter_dim, "inter_dim")?,
                rope_theta: layer.rope_theta,
                _pad0: 0,
                attn_norm_w: opt_ptr(layer.attn_norm_w, h, "attn_norm_w")?,
                attn_norm_b: opt_ptr(layer.attn_norm_b, h, "attn_norm_b")?,
                qkv_w: layer.qkv_w.as_ptr(),
                qkv_b: opt_ptr(layer.qkv_b, qkv_dim, "qkv_b")?,
                o_w: layer.o_w.as_ptr(),
                o_b: opt_ptr(layer.o_b, h, "o_b")?,
                attn_out_ln_w: opt_ptr(layer.attn_out_ln_w, h, "attn_out_ln_w")?,
                attn_out_ln_b: opt_ptr(layer.attn_out_ln_b, h, "attn_out_ln_b")?,
                mlp_norm_w: opt_ptr(layer.mlp_norm_w, h, "mlp_norm_w")?,
                mlp_norm_b: opt_ptr(layer.mlp_norm_b, h, "mlp_norm_b")?,
                ffn1_w: layer.ffn1_w.as_ptr(),
                ffn1_b: opt_ptr(layer.ffn1_b, ffn1_out, "ffn1_b")?,
                ffn2_w: layer.ffn2_w.as_ptr(),
                ffn2_b: opt_ptr(layer.ffn2_b, h, "ffn2_b")?,
                ffn_out_ln_w: opt_ptr(layer.ffn_out_ln_w, h, "ffn_out_ln_w")?,
                ffn_out_ln_b: opt_ptr(layer.ffn_out_ln_b, h, "ffn_out_ln_b")?,
            });
        }

        let raw_model = PrismEncoderModelDescExtRaw {
            base: PrismEncoderModelDescRaw {
                struct_size: std::mem::size_of::<PrismEncoderModelDescExtRaw>() as u32,
                abi_version: PRISM_HAL_ABI_VERSION,
                arch_kind: cfg.arch_kind as u32,
                vocab_size: to_u32(cfg.vocab_size, "vocab_size")?,
                hidden_size: to_u32(h, "hidden_size")?,
                num_layers: to_u32(cfg.num_layers, "num_layers")?,
                num_q_heads: to_u32(cfg.num_q_heads, "num_q_heads")?,
                num_kv_heads: to_u32(cfg.num_kv_heads, "num_kv_heads")?,
                head_dim: to_u32(cfg.head_dim, "head_dim")?,
                max_pos: to_u32(cfg.max_pos, "max_pos")?,
                type_vocab_size: to_u32(cfg.type_vocab_size, "type_vocab_size")?,
                eps: cfg.eps,
                word_emb: cfg.word_emb.as_ptr(),
                pos_emb: pos_ptr,
                type_emb: type_ptr,
                emb_ln_w: cfg.emb_ln_w.as_ptr(),
                emb_ln_b: emb_ln_b_ptr,
                final_ln_w: final_w_ptr,
                final_ln_b: final_b_ptr,
                layers: raw_layers.as_ptr(),
            },
            pos_offset: to_u32(cfg.pos_offset, "pos_offset")?,
        };

        let create_fn = unsafe { (*vt_ptr).create }.ok_or_else(|| {
            HalError::Unavailable("encoder graph vtable missing create".to_owned())
        })?;
        let handle = unsafe { create_fn((&raw const raw_model).cast::<PrismEncoderModelDescRaw>()) };
        if handle == 0 {
            return Err(HalError::KernelFailed(
                "encoder graph create returned null handle".to_owned(),
            ));
        }

        Ok(Self {
            vtable_keep_alive: keep_alive,
            vt: vt_ptr,
            handle,
            hidden_size: h,
        })
    }

    /// Executes a variable-length batch of sequences on the GPU in a single command stream.
    ///
    /// `seq_offsets` must have length `num_seqs + 1` with `seq_offsets[0] == 0`,
    /// strictly increasing offsets, and `seq_offsets[num_seqs] == token_ids.len()`.
    pub fn forward_batch(
        &self,
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        seq_offsets: &[u32],
        pool_mode: EncoderPoolMode,
        target_dims: usize,
    ) -> Result<Vec<f32>, HalError> {
        if seq_offsets.len() < 2 {
            return Err(HalError::InvalidArgument(
                "encoder graph forward_batch requires at least 1 sequence".to_owned(),
            ));
        }
        if seq_offsets[0] != 0 {
            return Err(HalError::InvalidArgument(
                "encoder graph seq_offsets[0] must be 0".to_owned(),
            ));
        }
        for pair in seq_offsets.windows(2) {
            if pair[1] <= pair[0] {
                return Err(HalError::InvalidArgument(
                    "encoder graph seq_offsets must be strictly increasing".to_owned(),
                ));
            }
        }
        let num_seqs = seq_offsets.len() - 1;
        let total_tokens = *seq_offsets.last().unwrap_or(&0) as usize;
        if token_ids.len() != total_tokens {
            return Err(HalError::InvalidArgument(format!(
                "encoder graph token_ids len {} != seq_offsets end {total_tokens}",
                token_ids.len()
            )));
        }
        if let Some(types) = token_type_ids
            && types.len() != total_tokens
        {
            return Err(HalError::InvalidArgument(format!(
                "encoder graph token_type_ids len {} != total_tokens {total_tokens}",
                types.len()
            )));
        }

        let out_dim = match pool_mode {
            EncoderPoolMode::MeanL2 if target_dims > 0 && target_dims < self.hidden_size => {
                target_dims
            }
            _ => self.hidden_size,
        };
        let out_len = match pool_mode {
            EncoderPoolMode::RawAll => total_tokens.checked_mul(self.hidden_size),
            EncoderPoolMode::MeanL2 | EncoderPoolMode::Cls => num_seqs.checked_mul(out_dim),
        }
        .ok_or_else(|| HalError::InvalidArgument("encoder graph output len overflow".to_owned()))?;

        let mut out = vec![0.0f32; out_len];
        let fwd_fn = unsafe { (*self.vt).forward_batch }.ok_or_else(|| {
            HalError::Unavailable("encoder graph vtable missing forward_batch".to_owned())
        })?;
        let type_ptr = token_type_ids.map_or(ptr::null(), <[u32]>::as_ptr);
        let rc = unsafe {
            fwd_fn(
                self.handle,
                token_ids.as_ptr(),
                type_ptr,
                seq_offsets.as_ptr(),
                to_u32(num_seqs, "num_seqs")?,
                pool_mode as u32,
                to_u32(target_dims, "target_dims")?,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "encoder graph forward_batch returned {rc}"
            )));
        }
        let _ = &self.vtable_keep_alive;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use prism_protocol::AccelBackend;

    use super::*;

    #[test]
    fn cpu_device_reports_no_encoder_graph_and_auto_metal_supports_it()
    -> Result<(), Box<dyn std::error::Error>> {
        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        assert!(!cpu.supports_encoder_graph());

        let word_emb = vec![0.1f32; 16 * 8];
        let pos_emb = vec![0.05f32; 32 * 8];
        let emb_ln_w = vec![1.0f32; 8];
        let qkv_w = vec![0.02f32; 24 * 8];
        let o_w = vec![0.02f32; 8 * 8];
        let ffn1_w = vec![0.02f32; 16 * 8];
        let ffn2_w = vec![0.02f32; 8 * 16];
        let ln_w = vec![1.0f32; 8];

        let cfg = EncoderGraphConfig {
            arch_kind: EncoderArchKind::Bert,
            vocab_size: 16,
            hidden_size: 8,
            num_layers: 1,
            num_q_heads: 2,
            num_kv_heads: 2,
            head_dim: 4,
            max_pos: 32,
            pos_offset: 0,
            type_vocab_size: 0,
            eps: 1e-5,
            word_emb: &word_emb,
            pos_emb: Some(&pos_emb),
            type_emb: None,
            emb_ln_w: &emb_ln_w,
            emb_ln_b: None,
            final_ln_w: None,
            final_ln_b: None,
        };
        let layer = EncoderLayerRef {
            is_global: true,
            sliding_window: 0,
            inter_dim: 16,
            rope_theta: 0.0,
            attn_norm_w: None,
            attn_norm_b: None,
            qkv_w: &qkv_w,
            qkv_b: None,
            o_w: &o_w,
            o_b: None,
            attn_out_ln_w: Some(&ln_w),
            attn_out_ln_b: None,
            mlp_norm_w: None,
            mlp_norm_b: None,
            ffn1_w: &ffn1_w,
            ffn1_b: None,
            ffn2_w: &ffn2_w,
            ffn2_b: None,
            ffn_out_ln_w: Some(&ln_w),
            ffn_out_ln_b: None,
        };
        assert!(GpuEncoderGraph::create(&cpu, &cfg, &[layer]).is_err());

        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        if cfg!(target_os = "macos") {
            assert!(auto_dev.supports_encoder_graph());
        }
        if auto_dev.supports_encoder_graph() {
            let graph = Arc::new(GpuEncoderGraph::create(&auto_dev, &cfg, &[layer])?);
            // Invalid offsets rejected cleanly
            assert!(
                graph
                    .forward_batch(&[1, 2], None, &[0, 3], EncoderPoolMode::MeanL2, 0)
                    .is_err()
            );
            assert!(
                graph
                    .forward_batch(&[1, 2], None, &[0, 0, 2], EncoderPoolMode::MeanL2, 0)
                    .is_err()
            );
            // Single-token (M = 1) + dynamic scratch growth (M = 200)
            let m1 = graph.forward_batch(&[3], None, &[0, 1], EncoderPoolMode::MeanL2, 0)?;
            assert_eq!(m1.len(), 8);
            assert!(m1.iter().all(|v| v.is_finite()));

            let toks_big: Vec<u32> = (0..200).map(|i| (i % 16) as u32).collect();
            let big = graph.forward_batch(
                &toks_big,
                None,
                &[0, 3, 20, 84, 85, 200],
                EncoderPoolMode::MeanL2,
                4,
            )?;
            assert_eq!(big.len(), 5 * 4);
            assert!(big.iter().all(|v| v.is_finite()));

            // Concurrent execution across threads
            let handles: Vec<_> = (0..4)
                .map(|t| {
                    let g = Arc::clone(&graph);
                    std::thread::spawn(move || {
                        let ids = [1u32 + t, 2, 3, 4];
                        g.forward_batch(&ids, None, &[0, 1, 4], EncoderPoolMode::Cls, 0)
                    })
                })
                .collect();
            for h in handles {
                let res = h.join().map_err(|_| "thread panicked")??;
                assert_eq!(res.len(), 2 * 8);
                assert!(res.iter().all(|v| v.is_finite()));
            }

            // Verify ABI 210 layout compatibility and pos_offset indexing on GPU.
            assert_eq!(
                std::mem::offset_of!(PrismEncoderModelDescExtRaw, pos_offset),
                std::mem::size_of::<PrismEncoderModelDescRaw>()
            );
            let zero_word = vec![0.0f32; 16 * 8];
            let mut distinct_pos = vec![0.0f32; 8 * 8];
            distinct_pos[0..8].copy_from_slice(&[-5.0, 5.0, -5.0, 5.0, -5.0, 5.0, -5.0, 5.0]);
            distinct_pos[8..16].copy_from_slice(&[-5.0, -5.0, 5.0, 5.0, -5.0, -5.0, 5.0, 5.0]);
            distinct_pos[16..24].copy_from_slice(&[7.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]);
            let zero_qkv = vec![0.0f32; 24 * 8];
            let zero_o = vec![0.0f32; 8 * 8];
            let zero_ffn1 = vec![0.0f32; 16 * 8];
            let zero_ffn2 = vec![0.0f32; 8 * 16];
            let pos_cfg = EncoderGraphConfig {
                pos_offset: 2,
                max_pos: 8,
                word_emb: &zero_word,
                pos_emb: Some(&distinct_pos),
                ..cfg
            };
            let zero_layer = EncoderLayerRef {
                qkv_w: &zero_qkv,
                o_w: &zero_o,
                ffn1_w: &zero_ffn1,
                ffn2_w: &zero_ffn2,
                ..layer
            };
            let pos_graph = GpuEncoderGraph::create(&auto_dev, &pos_cfg, &[zero_layer])?;
            let raw = pos_graph.forward_batch(&[1], None, &[0, 1], EncoderPoolMode::RawAll, 0)?;
            assert_eq!(raw.len(), 8);
            // Position 0 + pos_offset 2 => row 2: [7, -1, -1, -1, -1, -1, -1, -1]
            // After LN: index 0 is +sqrt(7) ~= +2.6458, indices 1..8 are -1/sqrt(7) ~= -0.3780.
            assert!(
                (raw[0] - 7.0f32.sqrt()).abs() < 2e-2,
                "expected pos_offset=2 row 2 peak at dim 0, got {:?}",
                raw
            );
            for &val in &raw[1..] {
                assert!(
                    (val + 1.0 / 7.0f32.sqrt()).abs() < 2e-2,
                    "expected pos_offset=2 row 2 tail value, got {:?}",
                    raw
                );
            }
        }
        Ok(())
    }

    struct TestRng(u64);

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0x9E37_79B9_7F4A_7C15)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            // Map to [-scale, +scale] deterministically.
            let u = ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0);
            (u * 2.0 - 1.0) * scale
        }

        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32(scale)).collect()
        }
    }

    fn cpu_erf(x: f32) -> f32 {
        let ax = x.abs();
        if ax >= 6.0 {
            return if x >= 0.0 { 1.0 } else { -1.0 };
        }
        let t = 1.0 / (1.0 + 0.327_591_1 * ax);
        let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t;
        let res = 1.0 - poly * (-ax * ax).exp();
        if x >= 0.0 { res } else { -res }
    }

    fn cpu_gelu(x: f32) -> f32 {
        const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
        0.5 * x * (1.0 + cpu_erf(x * INV_SQRT2))
    }

    fn cpu_layernorm_row(src: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32, dst: &mut [f32]) {
        let h = src.len();
        let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / (h as f64);
        let var = src
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (h as f64);
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
        for d in 0..h {
            let mut v = ((f64::from(src[d]) - mean) * inv_std * f64::from(w[d])) as f32;
            if let Some(bias) = b {
                v += bias[d];
            }
            dst[d] = v;
        }
    }

    fn cpu_gemm_nt(
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            let a_row = &a[row * k..(row + 1) * k];
            let out_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let b_row = &b[col * k..(col + 1) * k];
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a_row[kk] * b_row[kk];
                }
                if let Some(bv) = bias {
                    acc += bv[col];
                }
                out_row[col] = acc;
            }
        }
        out
    }

    fn cpu_apply_rope_neox(
        buf: &mut [f32],
        heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) {
        let half = head_dim / 2;
        let pos_f = pos as f32;
        for h in 0..heads {
            let base = h * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / (head_dim as f32));
                let (s, c) = (pos_f * freq).sin_cos();
                let x0 = buf[base + i];
                let x1 = buf[base + half + i];
                buf[base + i] = x0 * c - x1 * s;
                buf[base + half + i] = x0 * s + x1 * c;
            }
        }
    }

    /// Independent pure-CPU FP32 mathematical truth reference for Bidirectional Encoder Graph.
    fn cpu_encoder_forward_truth(
        cfg: &EncoderGraphConfig<'_>,
        layers: &[EncoderLayerRef<'_>],
        token_ids: &[u32],
        token_type_ids: Option<&[u32]>,
        seq_offsets: &[u32],
        pool_mode: EncoderPoolMode,
        target_dims: usize,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let h = cfg.hidden_size;
        let total_tokens = token_ids.len();
        let num_seqs = seq_offsets.len() - 1;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let heads_per_kv = cfg.num_q_heads / cfg.num_kv_heads;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let is_mb = cfg.arch_kind == EncoderArchKind::ModernBert;

        let mut local_pos = vec![0usize; total_tokens];
        for s in 0..num_seqs {
            let beg = seq_offsets[s] as usize;
            let end = seq_offsets[s + 1] as usize;
            for (offset, slot) in local_pos[beg..end].iter_mut().enumerate() {
                *slot = offset;
            }
        }

        let mut hidden = vec![0.0f32; total_tokens * h];
        for g in 0..total_tokens {
            let wid = (token_ids[g] as usize).min(cfg.vocab_size - 1);
            let mut raw = vec![0.0f32; h];
            for d in 0..h {
                let mut v = cfg.word_emb[wid * h + d];
                if !is_mb {
                    let pos_emb = cfg.pos_emb.ok_or("BERT requires pos_emb")?;
                    let lp = local_pos[g];
                    let pid = if cfg.pos_offset < cfg.max_pos && lp < (cfg.max_pos - cfg.pos_offset)
                    {
                        lp + cfg.pos_offset
                    } else {
                        cfg.max_pos - 1
                    };
                    v += pos_emb[pid * h + d];
                    if let Some(te) = cfg.type_emb
                        && cfg.type_vocab_size > 0
                    {
                        let ty = token_type_ids
                            .map_or(0usize, |t| t[g] as usize)
                            .min(cfg.type_vocab_size - 1);
                        v += te[ty * h + d];
                    }
                }
                raw[d] = v;
            }
            cpu_layernorm_row(
                &raw,
                cfg.emb_ln_w,
                cfg.emb_ln_b,
                cfg.eps,
                &mut hidden[g * h..(g + 1) * h],
            );
        }

        for layer in layers {
            let mut attn_in = hidden.clone();
            if is_mb && let Some(nw) = layer.attn_norm_w {
                for g in 0..total_tokens {
                    cpu_layernorm_row(
                        &hidden[g * h..(g + 1) * h],
                        nw,
                        layer.attn_norm_b,
                        cfg.eps,
                        &mut attn_in[g * h..(g + 1) * h],
                    );
                }
            }

            let qkv = cpu_gemm_nt(&attn_in, layer.qkv_w, total_tokens, qkv_dim, h, layer.qkv_b);
            let mut q_all = vec![0.0f32; total_tokens * q_dim];
            let mut k_all = vec![0.0f32; total_tokens * kv_dim];
            let mut v_all = vec![0.0f32; total_tokens * kv_dim];
            for g in 0..total_tokens {
                let row = &qkv[g * qkv_dim..(g + 1) * qkv_dim];
                q_all[g * q_dim..(g + 1) * q_dim].copy_from_slice(&row[..q_dim]);
                k_all[g * kv_dim..(g + 1) * kv_dim].copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                v_all[g * kv_dim..(g + 1) * kv_dim].copy_from_slice(&row[q_dim + kv_dim..]);
                if is_mb {
                    cpu_apply_rope_neox(
                        &mut q_all[g * q_dim..(g + 1) * q_dim],
                        cfg.num_q_heads,
                        cfg.head_dim,
                        local_pos[g],
                        layer.rope_theta,
                    );
                    cpu_apply_rope_neox(
                        &mut k_all[g * kv_dim..(g + 1) * kv_dim],
                        cfg.num_kv_heads,
                        cfg.head_dim,
                        local_pos[g],
                        layer.rope_theta,
                    );
                }
            }

            let is_global_eff = if is_mb { layer.is_global } else { true };
            let half_win = (layer.sliding_window / 2) as usize;
            let mut attn_out = vec![0.0f32; total_tokens * q_dim];
            for s in 0..num_seqs {
                let seq_start = seq_offsets[s] as usize;
                let seq_end = seq_offsets[s + 1] as usize;
                let seq_len = seq_end - seq_start;
                for qh in 0..cfg.num_q_heads {
                    let kvh = qh / heads_per_kv;
                    for q_loc in 0..seq_len {
                        let q_tok = seq_start + q_loc;
                        let q_vec = &q_all[q_tok * q_dim + qh * cfg.head_dim
                            ..q_tok * q_dim + (qh + 1) * cfg.head_dim];
                        let k_begin = if is_global_eff {
                            0
                        } else {
                            q_loc.saturating_sub(half_win)
                        };
                        let k_finish = if is_global_eff {
                            seq_len
                        } else {
                            (q_loc + half_win + 1).min(seq_len)
                        };
                        let mut scores = Vec::with_capacity(k_finish - k_begin);
                        let mut max_s = f32::NEG_INFINITY;
                        for k_loc in k_begin..k_finish {
                            let k_tok = seq_start + k_loc;
                            let k_vec = &k_all[k_tok * kv_dim + kvh * cfg.head_dim
                                ..k_tok * kv_dim + (kvh + 1) * cfg.head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..cfg.head_dim {
                                dot += q_vec[d] * k_vec[d];
                            }
                            let sc = dot * attn_scale;
                            if sc > max_s {
                                max_s = sc;
                            }
                            scores.push(sc);
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - max_s).exp();
                            denom += *sc;
                        }
                        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                        let dst = &mut attn_out[q_tok * q_dim + qh * cfg.head_dim
                            ..q_tok * q_dim + (qh + 1) * cfg.head_dim];
                        for (idx, k_loc) in (k_begin..k_finish).enumerate() {
                            let w = scores[idx] * inv_denom;
                            let v_tok = seq_start + k_loc;
                            let v_vec = &v_all[v_tok * kv_dim + kvh * cfg.head_dim
                                ..v_tok * kv_dim + (kvh + 1) * cfg.head_dim];
                            for d in 0..cfg.head_dim {
                                dst[d] += w * v_vec[d];
                            }
                        }
                    }
                }
            }

            let o_proj = cpu_gemm_nt(&attn_out, layer.o_w, total_tokens, h, q_dim, layer.o_b);
            let mut ffn_in = vec![0.0f32; total_tokens * h];
            for g in 0..total_tokens {
                for d in 0..h {
                    hidden[g * h + d] += o_proj[g * h + d];
                }
                if is_mb {
                    let mw = layer.mlp_norm_w.ok_or("ModernBERT requires mlp_norm_w")?;
                    cpu_layernorm_row(
                        &hidden[g * h..(g + 1) * h],
                        mw,
                        layer.mlp_norm_b,
                        cfg.eps,
                        &mut ffn_in[g * h..(g + 1) * h],
                    );
                } else {
                    let aw = layer.attn_out_ln_w.ok_or("BERT requires attn_out_ln_w")?;
                    let mut normed = vec![0.0f32; h];
                    cpu_layernorm_row(
                        &hidden[g * h..(g + 1) * h],
                        aw,
                        layer.attn_out_ln_b,
                        cfg.eps,
                        &mut normed,
                    );
                    hidden[g * h..(g + 1) * h].copy_from_slice(&normed);
                    ffn_in[g * h..(g + 1) * h].copy_from_slice(&normed);
                }
            }

            let ffn1_out = if is_mb {
                layer.inter_dim * 2
            } else {
                layer.inter_dim
            };
            let ffn1 = cpu_gemm_nt(&ffn_in, layer.ffn1_w, total_tokens, ffn1_out, h, layer.ffn1_b);
            let mut act = vec![0.0f32; total_tokens * layer.inter_dim];
            for g in 0..total_tokens {
                if !is_mb {
                    for d in 0..layer.inter_dim {
                        act[g * layer.inter_dim + d] = cpu_gelu(ffn1[g * layer.inter_dim + d]);
                    }
                } else {
                    let row = &ffn1[g * ffn1_out..(g + 1) * ffn1_out];
                    for d in 0..layer.inter_dim {
                        act[g * layer.inter_dim + d] =
                            cpu_gelu(row[d]) * row[layer.inter_dim + d];
                    }
                }
            }
            let ffn2 = cpu_gemm_nt(&act, layer.ffn2_w, total_tokens, h, layer.inter_dim, layer.ffn2_b);
            for g in 0..total_tokens {
                for d in 0..h {
                    hidden[g * h + d] += ffn2[g * h + d];
                }
                if !is_mb {
                    let fw = layer.ffn_out_ln_w.ok_or("BERT requires ffn_out_ln_w")?;
                    let mut normed = vec![0.0f32; h];
                    cpu_layernorm_row(
                        &hidden[g * h..(g + 1) * h],
                        fw,
                        layer.ffn_out_ln_b,
                        cfg.eps,
                        &mut normed,
                    );
                    hidden[g * h..(g + 1) * h].copy_from_slice(&normed);
                }
            }
        }

        if is_mb {
            let fw = cfg.final_ln_w.ok_or("ModernBERT requires final_ln_w")?;
            for g in 0..total_tokens {
                let mut normed = vec![0.0f32; h];
                cpu_layernorm_row(
                    &hidden[g * h..(g + 1) * h],
                    fw,
                    cfg.final_ln_b,
                    cfg.eps,
                    &mut normed,
                );
                hidden[g * h..(g + 1) * h].copy_from_slice(&normed);
            }
        }

        let out_dim = match pool_mode {
            EncoderPoolMode::MeanL2 if target_dims > 0 && target_dims < h => target_dims,
            _ => h,
        };
        Ok(match pool_mode {
            EncoderPoolMode::RawAll => hidden,
            EncoderPoolMode::Cls => {
                let mut out = vec![0.0f32; num_seqs * out_dim];
                for s in 0..num_seqs {
                    let beg = seq_offsets[s] as usize;
                    out[s * out_dim..(s + 1) * out_dim]
                        .copy_from_slice(&hidden[beg * h..beg * h + out_dim]);
                }
                out
            }
            EncoderPoolMode::MeanL2 => {
                let mut out = vec![0.0f32; num_seqs * out_dim];
                for s in 0..num_seqs {
                    let beg = seq_offsets[s] as usize;
                    let end = seq_offsets[s + 1] as usize;
                    let inv_len = 1.0f32 / ((end - beg) as f32);
                    let mut sq = 0.0f64;
                    for d in 0..out_dim {
                        let mut acc = 0.0f32;
                        for t in beg..end {
                            acc += hidden[t * h + d];
                        }
                        let m = acc * inv_len;
                        out[s * out_dim + d] = m;
                        sq += f64::from(m) * f64::from(m);
                    }
                    let norm = sq.sqrt() as f32;
                    if norm > 1e-12 {
                        let inv_n = 1.0 / norm;
                        for d in 0..out_dim {
                            out[s * out_dim + d] *= inv_n;
                        }
                    }
                }
                out
            }
        })
    }

    fn assert_matches_cpu_truth(label: &str, gpu: &[f32], cpu: &[f32], max_abs_tol: f32, min_cos: f64) {
        assert_eq!(gpu.len(), cpu.len(), "{label}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut max_idx = 0usize;
        let mut dot = 0.0f64;
        let mut norm_g = 0.0f64;
        let mut norm_c = 0.0f64;
        for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            assert!(g.is_finite(), "{label}: non-finite GPU output at idx {i}: {g}");
            assert!(c.is_finite(), "{label}: non-finite CPU truth at idx {i}: {c}");
            let diff = (g - c).abs();
            if diff > max_abs {
                max_abs = diff;
                max_idx = i;
            }
            dot += f64::from(g) * f64::from(c);
            norm_g += f64::from(g) * f64::from(g);
            norm_c += f64::from(c) * f64::from(c);
        }
        let cos = if norm_g > 0.0 && norm_c > 0.0 {
            dot / (norm_g.sqrt() * norm_c.sqrt())
        } else {
            1.0
        };
        assert!(
            max_abs < max_abs_tol,
            "{label}: max_abs_diff={max_abs:.6} >= {max_abs_tol} at idx {max_idx} (gpu={}, cpu={}), cos={cos:.6}",
            gpu[max_idx],
            cpu[max_idx],
        );
        assert!(
            cos >= min_cos,
            "{label}: cosine_sim={cos:.6} < {min_cos} (max_abs_diff={max_abs:.6})"
        );
    }

    struct OwnedLayerWeights {
        is_global: bool,
        sliding_window: u32,
        inter_dim: usize,
        rope_theta: f32,
        attn_norm_w: Option<Vec<f32>>,
        attn_norm_b: Option<Vec<f32>>,
        qkv_w: Vec<f32>,
        qkv_b: Option<Vec<f32>>,
        o_w: Vec<f32>,
        o_b: Option<Vec<f32>>,
        attn_out_ln_w: Option<Vec<f32>>,
        attn_out_ln_b: Option<Vec<f32>>,
        mlp_norm_w: Option<Vec<f32>>,
        mlp_norm_b: Option<Vec<f32>>,
        ffn1_w: Vec<f32>,
        ffn1_b: Option<Vec<f32>>,
        ffn2_w: Vec<f32>,
        ffn2_b: Option<Vec<f32>>,
        ffn_out_ln_w: Option<Vec<f32>>,
        ffn_out_ln_b: Option<Vec<f32>>,
    }

    impl OwnedLayerWeights {
        fn as_ref(&self) -> EncoderLayerRef<'_> {
            EncoderLayerRef {
                is_global: self.is_global,
                sliding_window: self.sliding_window,
                inter_dim: self.inter_dim,
                rope_theta: self.rope_theta,
                attn_norm_w: self.attn_norm_w.as_deref(),
                attn_norm_b: self.attn_norm_b.as_deref(),
                qkv_w: &self.qkv_w,
                qkv_b: self.qkv_b.as_deref(),
                o_w: &self.o_w,
                o_b: self.o_b.as_deref(),
                attn_out_ln_w: self.attn_out_ln_w.as_deref(),
                attn_out_ln_b: self.attn_out_ln_b.as_deref(),
                mlp_norm_w: self.mlp_norm_w.as_deref(),
                mlp_norm_b: self.mlp_norm_b.as_deref(),
                ffn1_w: &self.ffn1_w,
                ffn1_b: self.ffn1_b.as_deref(),
                ffn2_w: &self.ffn2_w,
                ffn2_b: self.ffn2_b.as_deref(),
                ffn_out_ln_w: self.ffn_out_ln_w.as_deref(),
                ffn_out_ln_b: self.ffn_out_ln_b.as_deref(),
            }
        }
    }

    #[derive(Clone, Copy)]
    struct TestModelDims {
        h: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        inter_dim: usize,
    }

    fn make_modernbert_layer(
        rng: &mut TestRng,
        dims: TestModelDims,
        is_global: bool,
        sliding_window: u32,
        with_attn_norm: bool,
    ) -> OwnedLayerWeights {
        let h = dims.h;
        let inter_dim = dims.inter_dim;
        let q_dim = dims.q_heads * dims.head_dim;
        let kv_dim = dims.kv_heads * dims.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let s_h = 0.25 / (h as f32).sqrt();
        let s_q = 0.25 / (q_dim as f32).sqrt();
        let s_i = 0.25 / (inter_dim as f32).sqrt();
        OwnedLayerWeights {
            is_global,
            sliding_window,
            inter_dim,
            rope_theta: if is_global { 160_000.0 } else { 10_000.0 },
            attn_norm_w: with_attn_norm.then(|| (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect()),
            attn_norm_b: with_attn_norm.then(|| rng.vec(h, 0.05)),
            qkv_w: rng.vec(qkv_dim * h, s_h * 2.5),
            qkv_b: Some(rng.vec(qkv_dim, 0.05)),
            o_w: rng.vec(h * q_dim, s_q),
            o_b: Some(rng.vec(h, 0.02)),
            attn_out_ln_w: None,
            attn_out_ln_b: None,
            mlp_norm_w: Some((0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect()),
            mlp_norm_b: Some(rng.vec(h, 0.05)),
            ffn1_w: rng.vec(inter_dim * 2 * h, s_h),
            ffn1_b: Some(rng.vec(inter_dim * 2, 0.02)),
            ffn2_w: rng.vec(h * inter_dim, s_i),
            ffn2_b: Some(rng.vec(h, 0.02)),
            ffn_out_ln_w: None,
            ffn_out_ln_b: None,
        }
    }

    #[test]
    fn fa2_bert_global_hd64_seq64_and_257_matches_cpu_truth()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        if !dev.supports_encoder_graph() {
            return Ok(());
        }

        let mut rng = TestRng::new(0xFA20_0001);
        let vocab = 64usize;
        let h = 256usize;
        let q_heads = 4usize;
        let kv_heads = 4usize;
        let head_dim = 64usize;
        let inter_dim = 128usize;
        let max_pos = 300usize;
        let q_dim = q_heads * head_dim;
        let qkv_dim = q_dim * 3;

        let word_emb = rng.vec(vocab * h, 0.6);
        let pos_emb = rng.vec(max_pos * h, 0.25);
        let emb_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
        let emb_ln_b = rng.vec(h, 0.05);

        let s_h = 0.25 / (h as f32).sqrt();
        let s_q = 0.25 / (q_dim as f32).sqrt();
        let s_i = 0.25 / (inter_dim as f32).sqrt();
        let layer_w = OwnedLayerWeights {
            is_global: true,
            sliding_window: 0,
            inter_dim,
            rope_theta: 0.0,
            attn_norm_w: None,
            attn_norm_b: None,
            qkv_w: rng.vec(qkv_dim * h, s_h * 2.5),
            qkv_b: Some(rng.vec(qkv_dim, 0.05)),
            o_w: rng.vec(h * q_dim, s_q),
            o_b: Some(rng.vec(h, 0.02)),
            attn_out_ln_w: Some((0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect()),
            attn_out_ln_b: Some(rng.vec(h, 0.03)),
            mlp_norm_w: None,
            mlp_norm_b: None,
            ffn1_w: rng.vec(inter_dim * h, s_h),
            ffn1_b: Some(rng.vec(inter_dim, 0.02)),
            ffn2_w: rng.vec(h * inter_dim, s_i),
            ffn2_b: Some(rng.vec(h, 0.02)),
            ffn_out_ln_w: Some((0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect()),
            ffn_out_ln_b: Some(rng.vec(h, 0.03)),
        };

        let cfg = EncoderGraphConfig {
            arch_kind: EncoderArchKind::Bert,
            vocab_size: vocab,
            hidden_size: h,
            num_layers: 1,
            num_q_heads: q_heads,
            num_kv_heads: kv_heads,
            head_dim,
            max_pos,
            pos_offset: 2,
            type_vocab_size: 0,
            eps: 1e-5,
            word_emb: &word_emb,
            pos_emb: Some(&pos_emb),
            type_emb: None,
            emb_ln_w: &emb_ln_w,
            emb_ln_b: Some(&emb_ln_b),
            final_ln_w: None,
            final_ln_b: None,
        };
        let layer_refs = [layer_w.as_ref()];
        let graph = GpuEncoderGraph::create(&dev, &cfg, &layer_refs)?;

        // 1. Exact tile multiple: seq_len = 64
        let toks_64: Vec<u32> = (0..64).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
        let gpu_64 = graph.forward_batch(&toks_64, None, &[0, 64], EncoderPoolMode::RawAll, 0)?;
        let cpu_64 = cpu_encoder_forward_truth(
            &cfg,
            &layer_refs,
            &toks_64,
            None,
            &[0, 64],
            EncoderPoolMode::RawAll,
            0,
        )?;
        assert_matches_cpu_truth("bert_hd64_seq64_raw", &gpu_64, &cpu_64, 2e-3, 0.9998);

        // 2. Non-32-multiple: seq_len = 257 (8 full tiles + 1-row partial tile)
        let toks_257: Vec<u32> = (0..257).map(|i| ((i * 11 + 5) % vocab) as u32).collect();
        let gpu_257 =
            graph.forward_batch(&toks_257, None, &[0, 257], EncoderPoolMode::RawAll, 0)?;
        let cpu_257 = cpu_encoder_forward_truth(
            &cfg,
            &layer_refs,
            &toks_257,
            None,
            &[0, 257],
            EncoderPoolMode::RawAll,
            0,
        )?;
        assert_matches_cpu_truth("bert_hd64_seq257_raw", &gpu_257, &cpu_257, 2e-3, 0.9998);

        let gpu_257_mean =
            graph.forward_batch(&toks_257, None, &[0, 257], EncoderPoolMode::MeanL2, 128)?;
        let cpu_257_mean = cpu_encoder_forward_truth(
            &cfg,
            &layer_refs,
            &toks_257,
            None,
            &[0, 257],
            EncoderPoolMode::MeanL2,
            128,
        )?;
        assert_matches_cpu_truth(
            "bert_hd64_seq257_meanl2",
            &gpu_257_mean,
            &cpu_257_mean,
            2e-3,
            0.9998,
        );

        Ok(())
    }

    #[test]
    fn fa2_varlen_gqa_swa_hd64_and_hd128_matches_cpu_truth()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        if !dev.supports_encoder_graph() {
            return Ok(());
        }

        // Case A: head_dim = 64, GQA q_heads = 8, kv_heads = 2, alternating SWA(64) + Global,
        // varlen multi-sequence batch [17, 65, 513].
        {
            let mut rng = TestRng::new(0xFA20_0064);
            let vocab = 128usize;
            let h = 128usize;
            let q_heads = 8usize;
            let kv_heads = 2usize;
            let head_dim = 64usize;
            let inter_dim = 96usize;

            let word_emb = rng.vec(vocab * h, 0.6);
            let emb_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let emb_ln_b = rng.vec(h, 0.05);
            let final_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let final_ln_b = rng.vec(h, 0.05);

            let dims = TestModelDims {
                h,
                q_heads,
                kv_heads,
                head_dim,
                inter_dim,
            };
            let l0_swa = make_modernbert_layer(&mut rng, dims, false, 64, false);
            let l1_global = make_modernbert_layer(&mut rng, dims, true, 0, true);

            let cfg = EncoderGraphConfig {
                arch_kind: EncoderArchKind::ModernBert,
                vocab_size: vocab,
                hidden_size: h,
                num_layers: 2,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim,
                max_pos: 0,
                pos_offset: 0,
                type_vocab_size: 0,
                eps: 1e-5,
                word_emb: &word_emb,
                pos_emb: None,
                type_emb: None,
                emb_ln_w: &emb_ln_w,
                emb_ln_b: Some(&emb_ln_b),
                final_ln_w: Some(&final_ln_w),
                final_ln_b: Some(&final_ln_b),
            };
            let layer_refs = [l0_swa.as_ref(), l1_global.as_ref()];
            let graph = GpuEncoderGraph::create(&dev, &cfg, &layer_refs)?;

            // Varlen batch [17, 65, 513] => offsets [0, 17, 82, 595]
            let offsets = [0u32, 17, 82, 595];
            let toks: Vec<u32> = (0..595).map(|i| ((i * 13 + 7) % vocab) as u32).collect();
            let gpu_raw =
                graph.forward_batch(&toks, None, &offsets, EncoderPoolMode::RawAll, 0)?;
            let cpu_raw = cpu_encoder_forward_truth(
                &cfg,
                &layer_refs,
                &toks,
                None,
                &offsets,
                EncoderPoolMode::RawAll,
                0,
            )?;
            assert_matches_cpu_truth(
                "modernbert_gqa8x2_hd64_swa64_varlen_17_65_513_raw",
                &gpu_raw,
                &cpu_raw,
                2e-3,
                0.9998,
            );

            // Verify SWA window boundary isolation on a single local SWA(64) layer (half_win=32):
            // Perturbing token 0 must NOT alter token 100 (distance 100 > 32), while perturbing
            // token 70 MUST alter token 100 (distance 30 <= 32).
            let swa_cfg = EncoderGraphConfig {
                num_layers: 1,
                ..cfg
            };
            let swa_layers = [l0_swa.as_ref()];
            let swa_graph = GpuEncoderGraph::create(&dev, &swa_cfg, &swa_layers)?;
            let mut toks_base: Vec<u32> = (0..160).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
            let out_base =
                swa_graph.forward_batch(&toks_base, None, &[0, 160], EncoderPoolMode::RawAll, 0)?;
            let cpu_swa = cpu_encoder_forward_truth(
                &swa_cfg,
                &swa_layers,
                &toks_base,
                None,
                &[0, 160],
                EncoderPoolMode::RawAll,
                0,
            )?;
            assert_matches_cpu_truth("modernbert_swa64_seq160", &out_base, &cpu_swa, 2e-3, 0.9998);

            // Perturb far-away token 0 -> token 100 must be bit-identical
            toks_base[0] = (toks_base[0] + 17) % (vocab as u32);
            let out_far =
                swa_graph.forward_batch(&toks_base, None, &[0, 160], EncoderPoolMode::RawAll, 0)?;
            let diff_far = out_base[100 * h..101 * h]
                .iter()
                .zip(&out_far[100 * h..101 * h])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_far < 1e-6,
                "SWA(64) leaked out-of-window token 0 into token 100: diff={diff_far}"
            );

            // Perturb in-window token 70 -> token 100 must change noticeably
            toks_base[70] = (toks_base[70] + 29) % (vocab as u32);
            let out_near =
                swa_graph.forward_batch(&toks_base, None, &[0, 160], EncoderPoolMode::RawAll, 0)?;
            let diff_near = out_far[100 * h..101 * h]
                .iter()
                .zip(&out_near[100 * h..101 * h])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_near > 1e-4,
                "SWA(64) ignored in-window token 70 at token 100: diff={diff_near}"
            );
        }

        // Case B: head_dim = 128, GQA q_heads = 8, kv_heads = 2, SWA(64) + Global,
        // varlen [17, 65, 513] + seq_len = 257.
        {
            let mut rng = TestRng::new(0xFA20_0128);
            let vocab = 128usize;
            let h = 128usize;
            let q_heads = 8usize;
            let kv_heads = 2usize;
            let head_dim = 128usize;
            let inter_dim = 96usize;

            let word_emb = rng.vec(vocab * h, 0.6);
            let emb_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let emb_ln_b = rng.vec(h, 0.05);
            let final_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let final_ln_b = rng.vec(h, 0.05);

            let dims = TestModelDims {
                h,
                q_heads,
                kv_heads,
                head_dim,
                inter_dim,
            };
            let l0_swa = make_modernbert_layer(&mut rng, dims, false, 64, false);
            let l1_global = make_modernbert_layer(&mut rng, dims, true, 0, true);

            let cfg = EncoderGraphConfig {
                arch_kind: EncoderArchKind::ModernBert,
                vocab_size: vocab,
                hidden_size: h,
                num_layers: 2,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim,
                max_pos: 0,
                pos_offset: 0,
                type_vocab_size: 0,
                eps: 1e-5,
                word_emb: &word_emb,
                pos_emb: None,
                type_emb: None,
                emb_ln_w: &emb_ln_w,
                emb_ln_b: Some(&emb_ln_b),
                final_ln_w: Some(&final_ln_w),
                final_ln_b: Some(&final_ln_b),
            };
            let layer_refs = [l0_swa.as_ref(), l1_global.as_ref()];
            let graph = GpuEncoderGraph::create(&dev, &cfg, &layer_refs)?;

            let offsets = [0u32, 17, 82, 595];
            let toks: Vec<u32> = (0..595).map(|i| ((i * 19 + 3) % vocab) as u32).collect();
            let gpu_raw =
                graph.forward_batch(&toks, None, &offsets, EncoderPoolMode::RawAll, 0)?;
            let cpu_raw = cpu_encoder_forward_truth(
                &cfg,
                &layer_refs,
                &toks,
                None,
                &offsets,
                EncoderPoolMode::RawAll,
                0,
            )?;
            assert_matches_cpu_truth(
                "modernbert_gqa8x2_hd128_swa64_varlen_17_65_513_raw",
                &gpu_raw,
                &cpu_raw,
                2e-3,
                0.9998,
            );

            let gpu_cls = graph.forward_batch(&toks, None, &offsets, EncoderPoolMode::Cls, 0)?;
            let cpu_cls = cpu_encoder_forward_truth(
                &cfg,
                &layer_refs,
                &toks,
                None,
                &offsets,
                EncoderPoolMode::Cls,
                0,
            )?;
            assert_matches_cpu_truth(
                "modernbert_gqa8x2_hd128_varlen_cls",
                &gpu_cls,
                &cpu_cls,
                2e-3,
                0.9998,
            );
        }

        Ok(())
    }

    #[test]
    fn fa2_boundary_fallbacks_and_non_pow2_head_dim_match_cpu_truth()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        if !dev.supports_encoder_graph() {
            return Ok(());
        }

        // 1. Non-power-of-2 multiple-of-16 head_dim = 48 (FA2 path) + short fallback (seq_len=7)
        //    + mixed short/long batch [1, 64] (FA2 handles len=1 sequence inside long batch).
        {
            let mut rng = TestRng::new(0xFA20_0048);
            let vocab = 64usize;
            let h = 96usize;
            let q_heads = 4usize;
            let kv_heads = 2usize;
            let head_dim = 48usize;
            let inter_dim = 64usize;

            let word_emb = rng.vec(vocab * h, 0.6);
            let emb_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let final_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let l0 = make_modernbert_layer(
                &mut rng,
                TestModelDims {
                    h,
                    q_heads,
                    kv_heads,
                    head_dim,
                    inter_dim,
                },
                false,
                32,
                false,
            );
            let cfg = EncoderGraphConfig {
                arch_kind: EncoderArchKind::ModernBert,
                vocab_size: vocab,
                hidden_size: h,
                num_layers: 1,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim,
                max_pos: 0,
                pos_offset: 0,
                type_vocab_size: 0,
                eps: 1e-5,
                word_emb: &word_emb,
                pos_emb: None,
                type_emb: None,
                emb_ln_w: &emb_ln_w,
                emb_ln_b: None,
                final_ln_w: Some(&final_ln_w),
                final_ln_b: None,
            };
            let layer_refs = [l0.as_ref()];
            let graph = GpuEncoderGraph::create(&dev, &cfg, &layer_refs)?;

            // Short sequence (< 16 -> scalar fallback)
            let toks_7: Vec<u32> = (0..7).map(|i| (i * 3 % vocab) as u32).collect();
            let gpu_7 = graph.forward_batch(&toks_7, None, &[0, 7], EncoderPoolMode::RawAll, 0)?;
            let cpu_7 = cpu_encoder_forward_truth(
                &cfg,
                &layer_refs,
                &toks_7,
                None,
                &[0, 7],
                EncoderPoolMode::RawAll,
                0,
            )?;
            assert_matches_cpu_truth("hd48_short_fallback_seq7", &gpu_7, &cpu_7, 2e-3, 0.9998);

            // Mixed batch [1, 64] (max_seq_len=64 >= 16 -> FA2 handles len-1 and len-64 seqs)
            let toks_65: Vec<u32> = (0..65).map(|i| ((i * 5 + 2) % vocab) as u32).collect();
            let gpu_mix =
                graph.forward_batch(&toks_65, None, &[0, 1, 65], EncoderPoolMode::RawAll, 0)?;
            let cpu_mix = cpu_encoder_forward_truth(
                &cfg,
                &layer_refs,
                &toks_65,
                None,
                &[0, 1, 65],
                EncoderPoolMode::RawAll,
                0,
            )?;
            assert_matches_cpu_truth("hd48_swa32_mixed_1_64", &gpu_mix, &cpu_mix, 2e-3, 0.9998);
        }

        // 2. Non-16-aligned head_dim = 24 -> scalar fallback with long sequence seq_len = 40
        {
            let mut rng = TestRng::new(0xFA20_0024);
            let vocab = 64usize;
            let h = 48usize;
            let q_heads = 2usize;
            let kv_heads = 2usize;
            let head_dim = 24usize;
            let inter_dim = 64usize;

            let word_emb = rng.vec(vocab * h, 0.6);
            let emb_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let final_ln_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.next_f32(0.1)).collect();
            let l0 = make_modernbert_layer(
                &mut rng,
                TestModelDims {
                    h,
                    q_heads,
                    kv_heads,
                    head_dim,
                    inter_dim,
                },
                true,
                0,
                false,
            );
            let cfg = EncoderGraphConfig {
                arch_kind: EncoderArchKind::ModernBert,
                vocab_size: vocab,
                hidden_size: h,
                num_layers: 1,
                num_q_heads: q_heads,
                num_kv_heads: kv_heads,
                head_dim,
                max_pos: 0,
                pos_offset: 0,
                type_vocab_size: 0,
                eps: 1e-5,
                word_emb: &word_emb,
                pos_emb: None,
                type_emb: None,
                emb_ln_w: &emb_ln_w,
                emb_ln_b: None,
                final_ln_w: Some(&final_ln_w),
                final_ln_b: None,
            };
            let layer_refs = [l0.as_ref()];
            let graph = GpuEncoderGraph::create(&dev, &cfg, &layer_refs)?;

            let toks_40: Vec<u32> = (0..40).map(|i| ((i * 9 + 1) % vocab) as u32).collect();
            let gpu_40 =
                graph.forward_batch(&toks_40, None, &[0, 40], EncoderPoolMode::RawAll, 0)?;
            let cpu_40 = cpu_encoder_forward_truth(
                &cfg,
                &layer_refs,
                &toks_40,
                None,
                &[0, 40],
                EncoderPoolMode::RawAll,
                0,
            )?;
            assert_matches_cpu_truth("hd24_scalar_fallback_seq40", &gpu_40, &cpu_40, 2e-3, 0.9998);
        }

        Ok(())
    }
}
