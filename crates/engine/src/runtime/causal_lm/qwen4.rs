//! Qwen4-MoE (`qwen4_moe` / `Qwen4-35B-A3B`) architectural primitives:
//! - Multi-stream Gated Hyper-Connections (`Qwen4MoeTextGatedResidual`, `hc_count = 4`)
//! - On-demand zero-copy sharded Per-Layer N-gram Embedding (`Qwen4MoeTextPLELayer`)
//! - Streaming 3D fused expert loader (`experts.gate_up_proj` & `experts.down_proj`)

mod mtp;
mod ple;
mod qsa;

use std::path::{Path, PathBuf};

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;

use super::loader::{load_linear, should_eager_register_resident};
use super::ops::{safe_sigmoid, safe_silu};
use super::types::FusedExpertMlp;

pub use self::mtp::{MtpDraftShadow, Qwen4MtpHead};
pub(super) use self::ple::Qwen4PleLayer;
pub use self::ple::{Qwen4PleShadow, Qwen4PleState};
pub use self::qsa::{QsaIndexerShadow, QsaIndexerState, Qwen4QsaIndexer};

/// Discovers sidecar `mtp-*.gguf` files in `model_dir` (or its parent if `model_dir` is a file),
/// matching case-insensitive `mtp-` prefix and `.gguf` suffix, deterministically sorted by filename.
#[must_use]
pub fn collect_mtp_gguf_files(model_dir: &Path) -> Vec<PathBuf> {
    let dir = if model_dir.is_file() {
        model_dir.parent().unwrap_or(model_dir)
    } else {
        model_dir
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        let is_mtp = lower.starts_with("mtp-")
            || lower.starts_with("mtp_")
            || lower.contains("-mtp-")
            || lower.contains("_mtp_")
            || lower.ends_with("-mtp.gguf")
            || lower.ends_with("_mtp.gguf");
        if is_mtp && lower.ends_with(".gguf") {
            files.push(path);
        }
    }
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    files
}

/// Multi-stream Gated Residual (`attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer`).
pub(super) struct Qwen4GatedResidual {
    pub(super) hc_count: usize,
    pub(super) hidden_size: usize,
    pub(super) hc_norm: Vec<f32>,
    pub(super) input_mix_down: LinearLayer,
    pub(super) input_mix_up: LinearLayer,
    pub(super) block_inject: Option<LinearLayer>,
}

pub(super) struct HcReadBuffers<'a> {
    pub(super) normed: &'a mut [f32],
    pub(super) low: &'a mut [f32],
    pub(super) mix: &'a mut [f32],
    pub(super) mixed_out: &'a mut [f32],
    pub(super) inject_out: Option<&'a mut [f32]>,
}

impl Qwen4GatedResidual {
    pub(super) fn load(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        prefix: &str,
        use_combine: bool,
    ) -> Result<Self, InferError> {
        let cands = hc_tensor_candidates(prefix);
        let hc_norm = read_unit_offset_norm_candidates(store, &cands.norm, "hc_norm")?;
        let hidden_size = arch.hidden_size;
        let hc_count = if arch.hc_count <= 1
            && hidden_size > 0
            && hc_norm.len() > hidden_size
            && hc_norm.len().is_multiple_of(hidden_size)
        {
            hc_norm.len() / hidden_size
        } else {
            arch.hc_count.max(1)
        };
        let input_mix_up = load_linear_f32_candidates(
            store,
            device,
            &cands.up,
            QuantizationMode::Float,
            "hc_up",
        )?;
        let fused_di_name = cands
            .down_inject
            .iter()
            .find(|name| store.contains(name))
            .cloned();
        let (input_mix_down, block_inject) = if let Some(fused_name) = fused_di_name {
            let shape = store.tensor_shape(&fused_name)?;
            if shape.len() != 2 {
                return Err(InferError::InvalidArtifact(format!(
                    "expected 2D fused Qwen4 HC tensor '{fused_name}', got {shape:?}"
                )));
            }
            let (total_out, in_dim) = (shape[0], shape[1]);
            let low_rank = if arch.hc_lowrank > 0 {
                arch.hc_lowrank
            } else {
                input_mix_up.in_dim()
            };
            let inject_rows = total_out.checked_sub(low_rank).ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "fused Qwen4 HC '{fused_name}' out_dim {total_out} < low_rank {low_rank}"
                ))
            })?;
            let down_elems = low_rank.checked_mul(in_dim).ok_or_else(|| {
                InferError::InvalidArtifact(format!("HC down slice overflow on '{fused_name}'"))
            })?;
            let down_w = store.read_f32_slice(&fused_name, 0, down_elems)?;
            let down_layer =
                LinearLayer::from_f32(device, low_rank, in_dim, down_w, None, QuantizationMode::Float)?;
            let inject_layer = if use_combine {
                let inj_elems = inject_rows.checked_mul(in_dim).ok_or_else(|| {
                    InferError::InvalidArtifact(format!("HC inject slice overflow on '{fused_name}'"))
                })?;
                let inj_w = store.read_f32_slice(&fused_name, down_elems, inj_elems)?;
                Some(LinearLayer::from_f32(
                    device,
                    inject_rows,
                    in_dim,
                    inj_w,
                    None,
                    QuantizationMode::Float,
                )?)
            } else {
                None
            };
            (down_layer, inject_layer)
        } else {
            let down_layer = load_linear_f32_candidates(
                store,
                device,
                &cands.down,
                QuantizationMode::Float,
                "hc_down",
            )?;
            let inject_layer = if use_combine {
                Some(load_linear_f32_candidates(
                    store,
                    device,
                    &cands.inject,
                    QuantizationMode::Float,
                    "hc_inject",
                )?)
            } else {
                None
            };
            (down_layer, inject_layer)
        };
        Ok(Self {
            hc_count,
            hidden_size,
            hc_norm,
            input_mix_down,
            input_mix_up,
            block_inject,
        })
    }

    /// Loads the final `hyper_connection_mixer`, transparently falling back to `qwen4exp` `output_hc_*` naming.
    pub(super) fn load_final_mixer(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        prefix: &str,
    ) -> Result<Self, InferError> {
        let mixer_prefix = if prefix.ends_with("hyper_connection_mixer") {
            prefix.to_owned()
        } else {
            format!("{prefix}hyper_connection_mixer")
        };
        Self::load(store, device, arch, &mixer_prefix, false)
    }

    /// Computes `mixed_input` (`[H]`) and optional `injection_weights` (`[hc_count]`).
    pub(super) fn read_streams(
        &self,
        device: &HalDevice,
        hyper: &[f32],
        eps: f32,
        bufs: HcReadBuffers<'_>,
    ) -> Result<(), InferError> {
        let hc = self.hc_count;
        let h = self.hidden_size;
        let inv_hc = 1.0 / (hc as f32);
        grouped_rmsnorm_f32(device, hyper, &self.hc_norm, h, eps, bufs.normed)?;

        let low_dim = self.input_mix_down.out_dim();
        self.input_mix_down
            .forward_vec(device, bufs.normed, &mut bufs.low[..low_dim])?;
        for v in &mut bufs.low[..low_dim] {
            *v = safe_silu(*v * inv_hc);
        }
        self.input_mix_up
            .forward_vec(device, &bufs.low[..low_dim], bufs.mix)?;

        bufs.mixed_out.fill(0.0);
        for s in 0..hc {
            let base = s * h;
            for d in 0..h {
                bufs.mixed_out[d] += safe_sigmoid(bufs.mix[base + d]) * bufs.normed[base + d];
            }
        }
        for v in bufs.mixed_out.iter_mut() {
            *v *= inv_hc;
        }

        if let (Some(inj_layer), Some(inj_out)) = (&self.block_inject, bufs.inject_out) {
            inj_layer.forward_vec(device, bufs.normed, &mut inj_out[..hc])?;
            for v in &mut inj_out[..hc] {
                *v = 2.0 * safe_sigmoid(*v * inv_hc);
            }
        }
        Ok(())
    }

    pub(super) fn inject_into_streams(
        &self,
        block_out: &[f32],
        inject_weights: &[f32],
        hyper: &mut [f32],
    ) {
        let h = self.hidden_size;
        for (s, &w) in inject_weights.iter().take(self.hc_count).enumerate() {
            let base = s * h;
            for d in 0..h {
                hyper[base + d] += block_out[d] * w;
            }
        }
    }
}

/// Model-level Qwen4-MoE sidecar state attached to `CausalLmModel`.
pub(super) struct Qwen4ModelState {
    pub(super) hc_count: usize,
    pub(super) attn_hcs: Vec<Qwen4GatedResidual>,
    pub(super) mlp_hcs: Vec<Qwen4GatedResidual>,
    pub(super) final_mixer: Qwen4GatedResidual,
    pub(super) ple_layers: Vec<Qwen4PleLayer>,
    pub(super) mtp_head: Option<Qwen4MtpHead>,
}

/// Loads fused 3D MoE experts (`[E, 2*inter, H]` and `[E, H, inter]`), quantizing all experts
/// in parallel across CPU cores via `rayon` for fast cold load on 256-expert MoE models.
pub(super) fn load_fused_3d_experts(
    store: &SafeTensorsStore,
    device: &HalDevice,
    gate_up_name: &str,
    down_name: &str,
    quant: QuantizationMode,
) -> Result<Vec<FusedExpertMlp>, InferError> {
    use rayon::prelude::*;

    let gu_meta = store
        .meta(gate_up_name)
        .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{gate_up_name}'")))?;
    let dn_meta = store
        .meta(down_name)
        .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{down_name}'")))?;
    if gu_meta.shape.len() != 3 || dn_meta.shape.len() != 3 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 3D expert tensors for '{gate_up_name}' / '{down_name}'"
        )));
    }
    let num_experts = gu_meta.shape[0];
    let gu_out = gu_meta.shape[1];
    let gu_in = gu_meta.shape[2];
    let dn_out = dn_meta.shape[1];
    let dn_in = dn_meta.shape[2];
    let gu_stride = gu_out * gu_in;
    let dn_stride = dn_out * dn_in;

    (0..num_experts)
        .into_par_iter()
        .map(|e| {
            let gate_up_proj = if let Some(view) = store.ggml_3d_expert_view(gate_up_name, e) {
                LinearLayer::from_ggml_view_with_resident(device, view, None, should_eager_register_resident(device))
            } else {
                let gu_w = store.read_f32_slice(gate_up_name, e * gu_stride, gu_stride)?;
                LinearLayer::from_f32(device, gu_out, gu_in, gu_w, None, quant)?
            };
            let down_proj = if let Some(view) = store.ggml_3d_expert_view(down_name, e) {
                LinearLayer::from_ggml_view_with_resident(device, view, None, should_eager_register_resident(device))
            } else {
                let dn_w = store.read_f32_slice(down_name, e * dn_stride, dn_stride)?;
                LinearLayer::from_f32(device, dn_out, dn_in, dn_w, None, quant)?
            };
            Ok(FusedExpertMlp {
                gate_up_proj,
                down_proj,
            })
        })
        .collect()
}

pub(super) fn grouped_rmsnorm_f32(
    device: &HalDevice,
    input: &[f32],
    weight: &[f32],
    group_size: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), InferError> {
    let groups = input.len() / group_size.max(1);
    for g in 0..groups {
        let s = g * group_size;
        let e = s + group_size;
        device.rmsnorm_f32(&input[s..e], &weight[s..e], eps, &mut out[s..e])?;
    }
    Ok(())
}

fn read_unit_offset_norm(store: &SafeTensorsStore, name: &str) -> Result<Vec<f32>, InferError> {
    let (_, mut w) = store.read_f32(name)?;
    // `llama.cpp` GGUF conversion already bakes the `+1.0` unit offset into all Qwen4 norm tensors;
    // only HF Safetensors stores zero-centered norm weights requiring `+1.0`.
    if !store.is_gguf() {
        for v in &mut w {
            *v += 1.0;
        }
    }
    Ok(w)
}

pub(super) fn read_unit_offset_norm_candidates(
    store: &SafeTensorsStore,
    candidates: &[String],
    label: &str,
) -> Result<Vec<f32>, InferError> {
    for name in candidates {
        if store.contains(name) {
            return read_unit_offset_norm(store, name);
        }
    }
    Err(InferError::InvalidArtifact(format!(
        "missing Qwen4 norm tensor '{label}' (tried: {})",
        candidates.join(", ")
    )))
}

pub(super) fn opt_read_norm_candidates(
    store: &SafeTensorsStore,
    candidates: &[String],
    unit_offset: bool,
) -> Result<Option<Vec<f32>>, InferError> {
    for name in candidates {
        if store.contains(name) {
            let (_, mut w) = store.read_f32(name)?;
            if unit_offset {
                for v in &mut w {
                    *v += 1.0;
                }
            }
            return Ok(Some(w));
        }
    }
    Ok(None)
}

fn load_linear_f32(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    let weight_name = format!("{prefix}.weight");
    let resolved = if store.contains(&weight_name) {
        weight_name
    } else {
        prefix.to_owned()
    };
    load_linear_exact(store, device, &resolved, quant)
}

fn load_linear_exact(
    store: &SafeTensorsStore,
    device: &HalDevice,
    tensor_name: &str,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    if quant != QuantizationMode::Float
        && let Some(stem) = tensor_name.strip_suffix(".weight")
        && store.contains(tensor_name)
    {
        return load_linear(store, device, stem, quant);
    }
    let (shape, weights) = store.read_f32(tensor_name)?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 2D weight for {tensor_name}, got {shape:?}"
        )));
    }
    LinearLayer::from_f32(device, shape[0], shape[1], weights, None, quant)
}

pub(super) fn try_load_linear_candidates(
    store: &SafeTensorsStore,
    device: &HalDevice,
    tensor_names: &[String],
    quant: QuantizationMode,
) -> Result<Option<LinearLayer>, InferError> {
    for name in tensor_names {
        if store.contains(name) {
            return Ok(Some(load_linear_exact(store, device, name, quant)?));
        }
    }
    Ok(None)
}

pub(super) fn load_linear_f32_candidates(
    store: &SafeTensorsStore,
    device: &HalDevice,
    tensor_names: &[String],
    quant: QuantizationMode,
    label: &str,
) -> Result<LinearLayer, InferError> {
    try_load_linear_candidates(store, device, tensor_names, quant)?.ok_or_else(|| {
        InferError::InvalidArtifact(format!(
            "missing Qwen4 linear tensor '{label}' (tried: {})",
            tensor_names.join(", ")
        ))
    })
}

struct HcTensorCandidates {
    norm: Vec<String>,
    down: Vec<String>,
    up: Vec<String>,
    inject: Vec<String>,
    down_inject: Vec<String>,
}

fn hc_tensor_candidates(prefix: &str) -> HcTensorCandidates {
    let mut norm = vec![format!("{prefix}.hc_norm.weight")];
    let mut down = vec![format!("{prefix}.input_mix_weight_down.weight")];
    let mut up = vec![format!("{prefix}.input_mix_weight_up.weight")];
    let mut inject = vec![format!("{prefix}.block_inject_weight.weight")];
    let mut down_inject = Vec::new();

    if !prefix.starts_with("mtp.") && prefix.ends_with("hyper_connection_mixer") {
        norm.extend([
            "output_hc_norm.weight".to_owned(),
            "output_hc_norm".to_owned(),
            "model.hyper_connection_mixer.hc_norm.weight".to_owned(),
        ]);
        down.extend([
            "output_hc_down.weight".to_owned(),
            "output_hc_down".to_owned(),
            "model.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(),
        ]);
        up.extend([
            "output_hc_up.weight".to_owned(),
            "output_hc_up".to_owned(),
            "model.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(),
        ]);
        inject.extend([
            "output_hc_inject.weight".to_owned(),
            "output_hc_inject".to_owned(),
        ]);
    } else if let Some(layer_pfx) = prefix.strip_suffix(".attn_hyper_connection")
        && let Some(idx) = layer_pfx.rsplit('.').next().and_then(|s| s.parse::<usize>().ok())
    {
        norm.extend([
            format!("blk.{idx}.hc_attn_norm.weight"),
            format!("blk.{idx}.hc_attn_norm"),
            format!("blk.{idx}.attn_hc_norm.weight"),
            format!("blk.{idx}.attn_hc_norm"),
        ]);
        down.extend([
            format!("blk.{idx}.hc_attn_down.weight"),
            format!("blk.{idx}.attn_hc_down.weight"),
            format!("blk.{idx}.attn_hc_down"),
        ]);
        up.extend([
            format!("blk.{idx}.hc_attn_up.weight"),
            format!("blk.{idx}.hc_attn_up"),
            format!("blk.{idx}.attn_hc_up.weight"),
            format!("blk.{idx}.attn_hc_up"),
        ]);
        inject.extend([
            format!("blk.{idx}.hc_attn_inject.weight"),
            format!("blk.{idx}.attn_hc_inject.weight"),
            format!("blk.{idx}.attn_hc_inject"),
        ]);
        down_inject.extend([
            format!("blk.{idx}.hc_attn_down_inject.weight"),
            format!("blk.{idx}.hc_attn_down_inject"),
        ]);
    } else if let Some(layer_pfx) = prefix.strip_suffix(".mlp_hyper_connection")
        && let Some(idx) = layer_pfx.rsplit('.').next().and_then(|s| s.parse::<usize>().ok())
    {
        norm.extend([
            format!("blk.{idx}.hc_ffn_norm.weight"),
            format!("blk.{idx}.hc_ffn_norm"),
            format!("blk.{idx}.mlp_hc_norm.weight"),
            format!("blk.{idx}.mlp_hc_norm"),
            format!("blk.{idx}.ffn_hc_norm.weight"),
            format!("blk.{idx}.ffn_hc_norm"),
        ]);
        down.extend([
            format!("blk.{idx}.hc_ffn_down.weight"),
            format!("blk.{idx}.mlp_hc_down.weight"),
            format!("blk.{idx}.mlp_hc_down"),
            format!("blk.{idx}.ffn_hc_down.weight"),
            format!("blk.{idx}.ffn_hc_down"),
        ]);
        up.extend([
            format!("blk.{idx}.hc_ffn_up.weight"),
            format!("blk.{idx}.hc_ffn_up"),
            format!("blk.{idx}.mlp_hc_up.weight"),
            format!("blk.{idx}.mlp_hc_up"),
            format!("blk.{idx}.ffn_hc_up.weight"),
            format!("blk.{idx}.ffn_hc_up"),
        ]);
        inject.extend([
            format!("blk.{idx}.hc_ffn_inject.weight"),
            format!("blk.{idx}.mlp_hc_inject.weight"),
            format!("blk.{idx}.mlp_hc_inject"),
            format!("blk.{idx}.ffn_hc_inject.weight"),
            format!("blk.{idx}.ffn_hc_inject"),
        ]);
        down_inject.extend([
            format!("blk.{idx}.hc_ffn_down_inject.weight"),
            format!("blk.{idx}.hc_ffn_down_inject"),
        ]);
    }

    HcTensorCandidates {
        norm,
        down,
        up,
        inject,
        down_inject,
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use prism_protocol::AccelBackend;

    pub(super) fn write_test_safetensors(
        path: &Path,
        tensors: &[(&str, Vec<usize>, Vec<f32>)],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(
                    shape.iter().map(|&d| serde_json::Value::from(d)).collect(),
                ),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert((*name).to_owned(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(path, file_bytes)?;
        Ok(())
    }

    #[test]
    fn qwen4exp_output_hc_and_blk_hc_fallbacks_load() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let h = 4usize;
        let hc = 2usize;
        let hc_h = hc * h;
        let low = 2usize;
        let tensors = vec![
            ("output_hc_norm.weight", vec![hc_h], vec![0.0; hc_h]),
            ("output_hc_down.weight", vec![low, hc_h], vec![0.25; low * hc_h]),
            ("output_hc_up.weight", vec![hc_h, low], vec![0.25; hc_h * low]),
            ("blk.0.attn_hc_norm.weight", vec![hc_h], vec![0.0; hc_h]),
            ("blk.0.attn_hc_down.weight", vec![low, hc_h], vec![0.25; low * hc_h]),
            ("blk.0.attn_hc_up.weight", vec![hc_h, low], vec![0.25; hc_h * low]),
            ("blk.0.attn_hc_inject.weight", vec![hc, hc_h], vec![0.1; hc * hc_h]),
            ("blk.0.mlp_hc_norm.weight", vec![hc_h], vec![0.0; hc_h]),
            ("blk.0.mlp_hc_down.weight", vec![low, hc_h], vec![0.25; low * hc_h]),
            ("blk.0.mlp_hc_up.weight", vec![hc_h, low], vec![0.25; hc_h * low]),
            ("blk.0.mlp_hc_inject.weight", vec![hc, hc_h], vec![0.1; hc * hc_h]),
        ];
        let st_path = tmp.path().join("model.safetensors");
        write_test_safetensors(&st_path, &tensors)?;
        let store = SafeTensorsStore::open_file(&st_path)?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig {
            hidden_size: h,
            hc_count: hc,
            ..ModelArchConfig::default()
        };

        let final_mixer = Qwen4GatedResidual::load_final_mixer(&store, &dev, &arch, "model.")?;
        assert_eq!(final_mixer.hc_count, hc);
        assert!(final_mixer.block_inject.is_none());

        let attn_hc = Qwen4GatedResidual::load(
            &store,
            &dev,
            &arch,
            "model.layers.0.attn_hyper_connection",
            true,
        )?;
        assert!(attn_hc.block_inject.is_some());

        let mlp_hc = Qwen4GatedResidual::load(
            &store,
            &dev,
            &arch,
            "model.layers.0.mlp_hyper_connection",
            true,
        )?;
        assert!(mlp_hc.block_inject.is_some());
        Ok(())
    }

    #[test]
    fn collect_mtp_gguf_files_discovers_case_insensitive_sorted()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        std::fs::write(dir.join("model-00001.gguf"), b"GGUF")?;
        std::fs::write(dir.join("mmproj-model.gguf"), b"GGUF")?;
        std::fs::write(dir.join("MTP-b-shard.GGUF"), b"GGUF")?;
        std::fs::write(dir.join("mtp-a-shard.gguf"), b"GGUF")?;
        std::fs::write(dir.join("Qwen4-35B-A3B-MTP-BF16.gguf"), b"GGUF")?;
        std::fs::write(dir.join("mtp-notes.txt"), b"ignore")?;
        std::fs::create_dir(dir.join("mtp-subdir.gguf"))?;

        let found = collect_mtp_gguf_files(dir);
        let names: Vec<String> = found
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_owned))
            .collect();
        assert_eq!(
            names,
            vec!["MTP-b-shard.GGUF", "Qwen4-35B-A3B-MTP-BF16.gguf", "mtp-a-shard.gguf"]
        );
        assert!(crate::loader::gguf::is_gguf_sidecar_filename(
            "Qwen4-35B-A3B-MTP-BF16.gguf"
        ));
        Ok(())
    }
}
