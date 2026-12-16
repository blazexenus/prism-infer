//! Native Qwen4 Multi-Token Prediction (MTP) head loaded from `mtp.*` tensors.

use std::path::Path;

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::{
    HcReadBuffers, Qwen4GatedResidual, collect_mtp_gguf_files, load_linear_f32,
    read_unit_offset_norm,
};

/// Atomic rollback snapshot for Qwen4 MTP draft hidden state during speculative verification.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpDraftShadow {
    pub hidden: Vec<f32>,
    pub anchor_token: u32,
    pub pos: usize,
}

impl MtpDraftShadow {
    /// Captures a bit-exact snapshot of the MTP draft hidden state, anchor token, and position.
    #[must_use]
    pub fn capture(hidden: &[f32], anchor_token: u32, pos: usize) -> Self {
        Self {
            hidden: hidden.to_vec(),
            anchor_token,
            pos,
        }
    }

    /// Restores `hidden` bit-exactly from this snapshot and returns `(anchor_token, pos)`.
    pub fn restore(&self, hidden: &mut [f32]) -> Result<(u32, usize), InferError> {
        if hidden.len() != self.hidden.len() {
            return Err(InferError::InvalidRequest(format!(
                "MtpDraftShadow::restore length mismatch: dst {} != shadow {}",
                hidden.len(),
                self.hidden.len()
            )));
        }
        hidden.copy_from_slice(&self.hidden);
        Ok((self.anchor_token, self.pos))
    }

    #[must_use]
    pub fn hidden(&self) -> &[f32] {
        &self.hidden
    }

    #[must_use]
    pub const fn anchor_token(&self) -> u32 {
        self.anchor_token
    }

    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }
}

/// Native Qwen4 Multi-Token Prediction (MTP) head loaded from `mtp.*` tensors.
///
/// Fuses normalized token embedding `embed(tok_{t+1})` and normalized last hidden
/// state `hidden_t` via `mtp.fc_embedding` + `mtp.fc_hidden`, feeding the single
/// MTP transformer layer (`mtp.layers.0.*`) and `mtp.hyper_connection_mixer`.
pub struct Qwen4MtpHead {
    pub(in crate::runtime::causal_lm) pre_fc_norm_embedding: Vec<f32>,
    pub(in crate::runtime::causal_lm) pre_fc_norm_hidden: Vec<f32>,
    pub(in crate::runtime::causal_lm) fc_embedding: LinearLayer,
    pub(in crate::runtime::causal_lm) fc_hidden: LinearLayer,
    pub(in crate::runtime::causal_lm) hc_mixer: Qwen4GatedResidual,
    pub(in crate::runtime::causal_lm) shared_norm: Option<Vec<f32>>,
}

impl Qwen4MtpHead {
    /// Returns `true` if the safetensors store ships native Qwen4 `mtp.*` weights.
    #[must_use]
    pub fn is_present(store: &SafeTensorsStore) -> bool {
        store.contains("mtp.fc_embedding.weight")
            && store.contains("mtp.fc_hidden.weight")
            && store.contains("mtp.pre_fc_norm_embedding.weight")
            && store.contains("mtp.pre_fc_norm_hidden.weight")
    }

    pub(in crate::runtime::causal_lm) fn try_load(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<Option<Self>, InferError> {
        if !Self::is_present(store) {
            return Ok(None);
        }
        let pre_fc_norm_embedding = read_unit_offset_norm(store, "mtp.pre_fc_norm_embedding.weight")?;
        let pre_fc_norm_hidden = read_unit_offset_norm(store, "mtp.pre_fc_norm_hidden.weight")?;
        let fc_embedding = load_linear_f32(store, device, "mtp.fc_embedding", quant)?;
        let fc_hidden = load_linear_f32(store, device, "mtp.fc_hidden", quant)?;
        let hc_mixer = Qwen4GatedResidual::load(
            store,
            device,
            arch,
            "mtp.hyper_connection_mixer",
            false,
        )?;
        let shared_norm = if store.contains("mtp.shared_head.norm.weight") {
            Some(read_unit_offset_norm(store, "mtp.shared_head.norm.weight")?)
        } else if store.contains("mtp.norm.weight") {
            Some(read_unit_offset_norm(store, "mtp.norm.weight")?)
        } else {
            None
        };
        Ok(Some(Self {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            hc_mixer,
            shared_norm,
        }))
    }

    /// Attempts to load `Qwen4MtpHead` from `store` first, falling back to sidecar
    /// `mtp-*.gguf` files in `model_dir` opened via `SafeTensorsStore::open_gguf_files`.
    pub fn try_load_from_dir(
        model_dir: &Path,
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<Option<Self>, InferError> {
        if let Some(head) = Self::try_load(store, device, arch, quant)? {
            return Ok(Some(head));
        }
        let sidecar_files = collect_mtp_gguf_files(model_dir);
        if sidecar_files.is_empty() {
            return Ok(None);
        }
        let sidecar_store = SafeTensorsStore::open_gguf_files(&sidecar_files)?;
        Self::try_load_sidecar(&sidecar_store, device, arch, quant)
    }

    fn try_load_sidecar(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<Option<Self>, InferError> {
        if !Self::is_present(store) {
            return Ok(None);
        }
        let pre_fc_norm_embedding = read_unit_offset_norm(store, "mtp.pre_fc_norm_embedding.weight")?;
        let pre_fc_norm_hidden = read_unit_offset_norm(store, "mtp.pre_fc_norm_hidden.weight")?;
        let fc_embedding = load_linear_f32(store, device, "mtp.fc_embedding", quant)?;
        let fc_hidden = load_linear_f32(store, device, "mtp.fc_hidden", quant)?;
        let hc_mixer = if store.contains("mtp.hyper_connection_mixer.hc_norm.weight") {
            Qwen4GatedResidual::load(store, device, arch, "mtp.hyper_connection_mixer", false)?
        } else {
            Qwen4GatedResidual::load_final_mixer(store, device, arch, "model.")?
        };
        let shared_norm = if store.contains("mtp.shared_head.norm.weight") {
            Some(read_unit_offset_norm(store, "mtp.shared_head.norm.weight")?)
        } else if store.contains("mtp.norm.weight") {
            Some(read_unit_offset_norm(store, "mtp.norm.weight")?)
        } else if store.contains("output_norm.weight") {
            Some(read_unit_offset_norm(store, "output_norm.weight")?)
        } else {
            None
        };
        Ok(Some(Self {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            hc_mixer,
            shared_norm,
        }))
    }

    /// Captures an `MtpDraftShadow` snapshot for exact speculative rollback.
    #[must_use]
    pub fn capture_shadow(hidden: &[f32], anchor_token: u32, pos: usize) -> MtpDraftShadow {
        MtpDraftShadow::capture(hidden, anchor_token, pos)
    }

    /// Restores `hidden` from `shadow`, returning `(anchor_token, pos)`.
    pub fn restore_shadow(
        shadow: &MtpDraftShadow,
        hidden: &mut [f32],
    ) -> Result<(u32, usize), InferError> {
        shadow.restore(hidden)
    }

    /// Fuses `embed` and `hidden` into `out[0..H]` for the MTP draft transformer layer.
    pub fn fuse_input(
        &self,
        device: &HalDevice,
        embed: &[f32],
        hidden: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), InferError> {
        let h = embed.len();
        let mut norm_e = vec![0.0f32; h];
        let mut norm_h = vec![0.0f32; h];
        let mut part_h = vec![0.0f32; h];
        device.rmsnorm_f32(embed, &self.pre_fc_norm_embedding, eps, &mut norm_e)?;
        device.rmsnorm_f32(hidden, &self.pre_fc_norm_hidden, eps, &mut norm_h)?;
        self.fc_embedding.forward_vec(device, &norm_e, out)?;
        self.fc_hidden.forward_vec(device, &norm_h, &mut part_h)?;
        for (dst, src) in out.iter_mut().zip(part_h.iter()) {
            *dst += *src;
        }
        Ok(())
    }

    /// Produces the normalized draft hidden state `out_hidden[0..H]` for one resident
    /// `SpecDraftSource::NativeMtp` step from `(embed, prev_hidden)` without host cold IO.
    pub fn draft_step_hidden(
        &self,
        device: &HalDevice,
        embed: &[f32],
        prev_hidden: &[f32],
        eps: f32,
        out_hidden: &mut [f32],
    ) -> Result<(), InferError> {
        let h = embed.len();
        if h == 0 || prev_hidden.len() != h || out_hidden.len() != h {
            return Err(InferError::InvalidRequest(
                "Qwen4MtpHead::draft_step_hidden dimension mismatch".to_owned(),
            ));
        }
        let mut fused = vec![0.0f32; h];
        self.fuse_input(device, embed, prev_hidden, eps, &mut fused)?;

        let hc = self.hc_mixer.hc_count.max(1);
        let hc_h = hc.saturating_mul(h);
        if self.hc_mixer.hidden_size == h
            && self.hc_mixer.hc_norm.len() == hc_h
            && self.hc_mixer.input_mix_down.in_dim() == hc_h
            && self.hc_mixer.input_mix_up.out_dim() == hc_h
        {
            let mut hyper = vec![0.0f32; hc_h];
            for s in 0..hc {
                hyper[s * h..(s + 1) * h].copy_from_slice(&fused);
            }
            let mut normed = vec![0.0f32; hc_h];
            let mut low = vec![0.0f32; self.hc_mixer.input_mix_down.out_dim()];
            let mut mix = vec![0.0f32; hc_h];
            self.hc_mixer.read_streams(
                device,
                &hyper,
                eps,
                HcReadBuffers {
                    normed: &mut normed,
                    low: &mut low,
                    mix: &mut mix,
                    mixed_out: out_hidden,
                    inject_out: None,
                },
            )?;
            if let Some(norm_w) = self.shared_norm.as_deref().filter(|w| w.len() == h) {
                let mut tmp = vec![0.0f32; h];
                device.rmsnorm_f32(out_hidden, norm_w, eps, &mut tmp)?;
                out_hidden.copy_from_slice(&tmp);
            }
        } else {
            let norm_w = self
                .shared_norm
                .as_deref()
                .filter(|w| w.len() == h)
                .unwrap_or(&self.pre_fc_norm_hidden);
            device.rmsnorm_f32(&fused, norm_w, eps, out_hidden)?;
        }

        if !out_hidden.iter().all(|v| v.is_finite()) {
            return Err(InferError::InvalidArtifact(
                "Qwen4MtpHead::draft_step_hidden produced non-finite hidden values".to_owned(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn hc_count(&self) -> usize {
        self.hc_mixer.hc_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_protocol::AccelBackend;

    #[test]
    fn qwen4_mtp_head_fuse_works() -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let eye = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let head = Qwen4MtpHead {
            pre_fc_norm_embedding: vec![1.0; 4],
            pre_fc_norm_hidden: vec![1.0; 4],
            fc_embedding: LinearLayer::from_f32(&dev, 4, 4, eye.clone(), None, QuantizationMode::Float)?,
            fc_hidden: LinearLayer::from_f32(&dev, 4, 4, eye.clone(), None, QuantizationMode::Float)?,
            hc_mixer: Qwen4GatedResidual {
                hc_count: 4,
                hidden_size: 4,
                hc_norm: vec![1.0; 16],
                input_mix_down: LinearLayer::from_f32(&dev, 4, 4, eye.clone(), None, QuantizationMode::Float)?,
                input_mix_up: LinearLayer::from_f32(&dev, 4, 4, eye, None, QuantizationMode::Float)?,
                block_inject: None,
            },
            shared_norm: None,
        };
        let mut fused = vec![0.0f32; 4];
        head.fuse_input(&dev, &[1.0, 2.0, 3.0, 4.0], &[4.0, 3.0, 2.0, 1.0], 1e-6, &mut fused)?;
        assert_eq!(head.hc_count(), 4);
        assert!(fused.iter().all(|v| v.is_finite() && *v > 0.0));

        let mut draft_h = vec![0.0f32; 4];
        head.draft_step_hidden(&dev, &[1.0, 2.0, 3.0, 4.0], &[4.0, 3.0, 2.0, 1.0], 1e-6, &mut draft_h)?;
        assert!(draft_h.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn qwen4_mtp_head_full_hc_draft_step_works() -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let h = 4usize;
        let hc = 2usize;
        let hc_h = hc * h;
        let eye_4 = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let down = vec![0.25f32; 2 * hc_h];
        let up = vec![0.25f32; hc_h * 2];
        let head = Qwen4MtpHead {
            pre_fc_norm_embedding: vec![1.0; h],
            pre_fc_norm_hidden: vec![1.0; h],
            fc_embedding: LinearLayer::from_f32(&dev, h, h, eye_4.clone(), None, QuantizationMode::Float)?,
            fc_hidden: LinearLayer::from_f32(&dev, h, h, eye_4, None, QuantizationMode::Float)?,
            hc_mixer: Qwen4GatedResidual {
                hc_count: hc,
                hidden_size: h,
                hc_norm: vec![1.0; hc_h],
                input_mix_down: LinearLayer::from_f32(&dev, 2, hc_h, down, None, QuantizationMode::Float)?,
                input_mix_up: LinearLayer::from_f32(&dev, hc_h, 2, up, None, QuantizationMode::Float)?,
                block_inject: None,
            },
            shared_norm: Some(vec![1.0; h]),
        };
        let mut draft_h = vec![0.0f32; h];
        head.draft_step_hidden(&dev, &[0.5, -0.5, 1.0, 0.25], &[0.1, 0.2, 0.3, 0.4], 1e-6, &mut draft_h)?;
        assert!(draft_h.iter().all(|v| v.is_finite()));
        assert!(draft_h.iter().any(|&v| v.abs() > 1e-4));
        Ok(())
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_f32_gguf(
        path: &Path,
        tensors: &[(&str, &[usize], &[f32])],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 KV entry

        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen4exp");

        let mut offset = 0u64;
        for (name, hf_shape, data) in tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(hf_shape.len() as u32).to_le_bytes());
            // GGUF stores dimensions reversed relative to HuggingFace row-major shape
            for &dim in hf_shape.iter().rev() {
                buf.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
            buf.extend_from_slice(&offset.to_le_bytes());
            let byte_len = data.len() * 4;
            let padded = byte_len.div_ceil(32) * 32;
            offset += padded as u64;
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        for (_, _, data) in tensors {
            for &v in *data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            while !buf.len().is_multiple_of(32) {
                buf.push(0);
            }
        }
        std::fs::write(path, buf)?;
        Ok(())
    }

    #[test]
    fn try_load_from_dir_discovers_sidecar_mtp_gguf_with_output_hc_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();

        let h = 4usize;
        let hc = 2usize;
        let hc_h = hc * h;
        let low = 2usize;
        let zeros_h = vec![0.0_f32; h];
        let zeros_hc_h = vec![0.0_f32; hc_h];
        let eye_4 = vec![
            1.0_f32, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let down = vec![0.25_f32; low * hc_h];
        let up = vec![0.25_f32; hc_h * low];

        // Primary GGUF has no MTP tensors
        let main_path = dir.join("model.gguf");
        let emb_w = vec![0.1_f32; 8 * h];
        write_f32_gguf(&main_path, &[("token_embd.weight", &[8, h], &emb_w)])?;

        // Sidecar mtp-*.gguf provides mtp.* + output_hc_* fallback
        let mtp_path = dir.join("mtp-Qwen4-Test-F32.gguf");
        write_f32_gguf(
            &mtp_path,
            &[
                ("mtp.pre_fc_norm_embedding.weight", &[h], &zeros_h),
                ("mtp.pre_fc_norm_hidden.weight", &[h], &zeros_h),
                ("mtp.fc_embedding.weight", &[h, h], &eye_4),
                ("mtp.fc_hidden.weight", &[h, h], &eye_4),
                ("output_hc_norm.weight", &[hc_h], &zeros_hc_h),
                ("output_hc_down.weight", &[low, hc_h], &down),
                ("output_hc_up.weight", &[hc_h, low], &up),
                ("output_norm.weight", &[h], &zeros_h),
            ],
        )?;

        let store = SafeTensorsStore::open_dir(dir)?;
        assert!(!Qwen4MtpHead::is_present(&store));

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig {
            hidden_size: h,
            hc_count: hc,
            ..ModelArchConfig::default()
        };

        let head = Qwen4MtpHead::try_load_from_dir(dir, &store, &dev, &arch, QuantizationMode::Float)?
            .ok_or("expected sidecar mtp-*.gguf to load Qwen4MtpHead")?;
        assert_eq!(head.hc_count(), hc);
        assert!(head.shared_norm.is_some());

        let mut out_h = vec![0.0_f32; h];
        head.draft_step_hidden(&dev, &[1.0, 0.5, -0.5, 0.25], &[0.2, 0.4, 0.6, 0.8], 1e-6, &mut out_h)?;
        assert!(out_h.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn mtp_draft_shadow_capture_and_restore_is_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let h = 4usize;
        let eye_4 = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let head = Qwen4MtpHead {
            pre_fc_norm_embedding: vec![1.0; h],
            pre_fc_norm_hidden: vec![1.0; h],
            fc_embedding: LinearLayer::from_f32(&dev, h, h, eye_4.clone(), None, QuantizationMode::Float)?,
            fc_hidden: LinearLayer::from_f32(&dev, h, h, eye_4.clone(), None, QuantizationMode::Float)?,
            hc_mixer: Qwen4GatedResidual {
                hc_count: 1,
                hidden_size: h,
                hc_norm: vec![1.0; h],
                input_mix_down: LinearLayer::from_f32(&dev, h, h, eye_4.clone(), None, QuantizationMode::Float)?,
                input_mix_up: LinearLayer::from_f32(&dev, h, h, eye_4, None, QuantizationMode::Float)?,
                block_inject: None,
            },
            shared_norm: Some(vec![1.0; h]),
        };

        let mut hidden = vec![0.25, -0.5, 0.75, 1.25];
        let mut next_h = vec![0.0; h];
        head.draft_step_hidden(&dev, &[0.1, 0.2, 0.3, 0.4], &hidden, 1e-6, &mut next_h)?;

        let shadow = Qwen4MtpHead::capture_shadow(&next_h, 42, 7);
        let expected_bits: Vec<u32> = next_h.iter().map(|v| v.to_bits()).collect();

        // Simulate rejected speculative draft mutating hidden state
        let mut mutated = next_h.clone();
        head.draft_step_hidden(&dev, &[9.0, -3.0, 2.0, 1.0], &next_h, 1e-6, &mut mutated)?;
        assert_ne!(mutated, next_h);

        let (tok, pos) = Qwen4MtpHead::restore_shadow(&shadow, &mut mutated)?;
        assert_eq!(tok, 42);
        assert_eq!(pos, 7);
        let restored_bits: Vec<u32> = mutated.iter().map(|v| v.to_bits()).collect();
        assert_eq!(restored_bits, expected_bits);

        // Verify deterministic replay after rollback
        let mut replay_a = vec![0.0; h];
        let mut replay_b = vec![0.0; h];
        head.draft_step_hidden(&dev, &[0.5, 0.25, -0.25, 0.5], &next_h, 1e-6, &mut replay_a)?;
        head.draft_step_hidden(&dev, &[0.5, 0.25, -0.25, 0.5], &mutated, 1e-6, &mut replay_b)?;
        assert_eq!(replay_a, replay_b);
        hidden.copy_from_slice(&mutated);
        assert_eq!(hidden, next_h);
        Ok(())
    }
}
