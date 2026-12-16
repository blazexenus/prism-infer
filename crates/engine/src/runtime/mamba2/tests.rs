//! Unit tests for Mamba-2 SSD kernels, numerical stability, shadow rollback, and HF/GGUF loading.

use std::path::Path;

use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, QuantizationMode};

use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;

use super::{Mamba2Dims, Mamba2Layer, Mamba2Scratch, Mamba2StateShadow, mamba2_layer_indices};

fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let v = ((i * 37 + seed * 13 + 7) % 29) as f32 - 14.0;
            v * scale
        })
        .collect()
}

fn write_safetensors(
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
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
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

fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
    buf.extend_from_slice(val.as_bytes());
}

fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn write_gguf_f32(
    path: &Path,
    kv_entries: &[(&str, &str, Option<u32>)],
    tensors: &[(&str, Vec<usize>, Vec<f32>)],
) -> Result<(), Box<dyn std::error::Error>> {
    const ALIGN: usize = 32;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kv_entries.len() as u64).to_le_bytes());
    for &(k, s, u) in kv_entries {
        if let Some(uv) = u {
            push_kv_u32(&mut buf, k, uv);
        } else {
            push_kv_str(&mut buf, k, s);
        }
    }

    let mut payload = Vec::new();
    for (name, gguf_dims, data) in tensors {
        let rel_offset = payload.len() as u64;
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(gguf_dims.len() as u32).to_le_bytes());
        for &d in gguf_dims {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        buf.extend_from_slice(&rel_offset.to_le_bytes());
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let padded = align_up(payload.len(), ALIGN);
        payload.resize(padded, 0);
    }

    let data_start = align_up(buf.len(), ALIGN);
    buf.resize(data_start, 0);
    buf.extend_from_slice(&payload);
    std::fs::write(path, buf)?;
    Ok(())
}

fn synthetic_nemotron_arch(pattern: &str) -> ModelArchConfig {
    ModelArchConfig {
        model_type: "nemotron_h".to_owned(),
        hidden_size: 8,
        num_hidden_layers: pattern.len(),
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 4,
        rms_norm_eps: 1e-6,
        hybrid_override_pattern: Some(pattern.to_owned()),
        ssm_state_size: 4,
        ssm_num_heads: 4,
        ssm_head_dim: 4,
        ssm_ngroups: 2,
        ssm_conv_kernel: 4,
        ssm_expand: 2,
        weight_prefix: "backbone.".to_owned(),
        ..Default::default()
    }
}

fn write_synthetic_hf_layer(
    dir: &Path,
    arch: &ModelArchConfig,
    layer_idx: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let dims = Mamba2Dims {
        hidden_size: arch.hidden_size,
        nheads: arch.ssm_num_heads,
        headdim: arch.ssm_head_dim,
        d_state: arch.ssm_state_size,
        ngroups: arch.ssm_ngroups,
        d_conv: arch.ssm_conv_kernel,
        expand: arch.ssm_expand,
        rms_norm_eps: arch.rms_norm_eps,
        norm_before_gate: false,
    };
    let in_proj_w = det_vec(dims.in_proj_dim() * dims.hidden_size, 1, 0.04);
    let out_proj_w = det_vec(dims.hidden_size * dims.d_inner(), 2, 0.04);
    let conv_w = det_vec(dims.conv_dim() * dims.d_conv, 3, 0.05);
    let conv_b = det_vec(dims.conv_dim(), 4, 0.01);
    let a_log = vec![-0.5, -0.2, 0.0, 0.3];
    let d_vec = vec![1.0, 0.8, 1.2, 0.9];
    let dt_bias = vec![-0.5, 0.0, 0.5, 1.0];
    let norm_w = vec![1.0; dims.d_inner()];

    let p = format!("backbone.layers.{layer_idx}.mixer");
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            (&format!("{p}.in_proj.weight"), vec![dims.in_proj_dim(), dims.hidden_size], in_proj_w),
            (&format!("{p}.conv1d.weight"), vec![dims.conv_dim(), 1, dims.d_conv], conv_w),
            (&format!("{p}.conv1d.bias"), vec![dims.conv_dim()], conv_b),
            (&format!("{p}.A_log"), vec![dims.nheads], a_log),
            (&format!("{p}.D"), vec![dims.nheads], d_vec),
            (&format!("{p}.dt_bias"), vec![dims.nheads], dt_bias),
            (&format!("{p}.norm.weight"), vec![dims.d_inner()], norm_w),
            (&format!("{p}.out_proj.weight"), vec![dims.hidden_size, dims.d_inner()], out_proj_w),
        ],
    )
}

#[test]
fn decode_matches_prefill_and_hf_matches_gguf() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let hf_dir = tmp.path().join("hf");
    std::fs::create_dir_all(&hf_dir)?;

    let arch = synthetic_nemotron_arch("M-M*");
    assert_eq!(mamba2_layer_indices(&arch), vec![0, 2]);
    write_synthetic_hf_layer(&hf_dir, &arch, 0)?;

    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let hf_store = SafeTensorsStore::open_dir(&hf_dir)?;
    let layer_hf =
        Mamba2Layer::load_from_store(&hf_store, &device, &arch, 0, QuantizationMode::Float)?;

    // Hybrid pattern guard must reject non-Mamba2 layers ('-' / '*').
    let non_mamba = Mamba2Layer::load_from_store(&hf_store, &device, &arch, 1, QuantizationMode::Float);
    assert!(non_mamba.is_err());

    // Build equivalent GGUF with pre-negated `ssm_a = -exp(A_log)`.
    let gguf_path = tmp.path().join("nemotron_h.gguf");
    let dims = layer_hf.dims;
    let in_proj_w = det_vec(dims.in_proj_dim() * dims.hidden_size, 1, 0.04);
    let out_proj_w = det_vec(dims.hidden_size * dims.d_inner(), 2, 0.04);
    let conv_w = det_vec(dims.conv_dim() * dims.d_conv, 3, 0.05);
    let conv_b = det_vec(dims.conv_dim(), 4, 0.01);
    let ssm_a: Vec<f32> = [(-0.5f32), -0.2, 0.0, 0.3].iter().map(|v| -v.exp()).collect();
    let d_vec = vec![1.0, 0.8, 1.2, 0.9];
    let dt_bias = vec![-0.5, 0.0, 0.5, 1.0];
    let norm_w = vec![1.0; dims.d_inner()];

    write_gguf_f32(
        &gguf_path,
        &[
            ("general.architecture", "nemotron_h", None),
            ("nemotron_h.block_count", "", Some(4)),
            ("nemotron_h.embedding_length", "", Some(8)),
            ("nemotron_h.attention.head_count", "", Some(2)),
            ("nemotron_h.hybrid_override_pattern", "M-M*", None),
            ("nemotron_h.ssm.state_size", "", Some(4)),
            ("nemotron_h.ssm.time_step_rank", "", Some(4)),
            ("nemotron_h.ssm.inner_size", "", Some(16)),
            ("nemotron_h.ssm.group_count", "", Some(2)),
            ("nemotron_h.ssm.conv_kernel", "", Some(4)),
        ],
        &[
            ("blk.0.ssm_in.weight", vec![dims.hidden_size, dims.in_proj_dim()], in_proj_w),
            ("blk.0.ssm_conv1d.weight", vec![dims.d_conv, dims.conv_dim()], conv_w),
            ("blk.0.ssm_conv1d.bias", vec![dims.conv_dim()], conv_b),
            ("blk.0.ssm_a", vec![dims.nheads], ssm_a),
            ("blk.0.ssm_d", vec![dims.nheads], d_vec),
            ("blk.0.ssm_dt.bias", vec![dims.nheads], dt_bias),
            ("blk.0.ssm_norm.weight", vec![dims.d_inner()], norm_w),
            ("blk.0.ssm_out.weight", vec![dims.d_inner(), dims.hidden_size], out_proj_w),
        ],
    )?;
    let gguf_store = SafeTensorsStore::open_file(&gguf_path)?;
    let layer_gguf =
        Mamba2Layer::load_from_store(&gguf_store, &device, &arch, 0, QuantizationMode::Float)?;

    let seq_len = 10usize;
    let x_seq = det_vec(seq_len * dims.hidden_size, 9, 0.15);

    // 1. Step-by-step decode reference.
    let mut dec_state = layer_hf.new_state()?;
    let mut dec_scratch = Mamba2Scratch::for_dims(&dims);
    let mut dec_out = vec![0.0f32; seq_len * dims.hidden_size];
    for t in 0..seq_len {
        let h = dims.hidden_size;
        layer_hf.forward_decode(
            &device,
            &x_seq[t * h..(t + 1) * h],
            &mut dec_state,
            &mut dec_scratch,
            &mut dec_out[t * h..(t + 1) * h],
        )?;
    }

    // 2. Multi-token prefill must match step-by-step decode (< 1e-4) in output and final state.
    let mut pre_state = layer_hf.new_state()?;
    let mut pre_scratch = Mamba2Scratch::for_dims(&dims);
    let mut pre_out = vec![0.0f32; seq_len * dims.hidden_size];
    layer_hf.forward_prefill(
        &device,
        &x_seq,
        seq_len,
        &mut pre_state,
        &mut pre_scratch,
        &mut pre_out,
    )?;

    for (idx, (&d_v, &p_v)) in dec_out.iter().zip(pre_out.iter()).enumerate() {
        let diff = (d_v - p_v).abs();
        assert!(diff < 1e-4, "output[{idx}] decode={d_v} prefill={p_v} diff={diff}");
    }
    for (idx, (&d_s, &p_s)) in dec_state
        .conv_state
        .iter()
        .zip(pre_state.conv_state.iter())
        .enumerate()
    {
        assert!((d_s - p_s).abs() < 1e-5, "conv_state[{idx}] diff={}", (d_s - p_s).abs());
    }
    for (idx, (&d_s, &p_s)) in dec_state
        .ssm_state
        .iter()
        .zip(pre_state.ssm_state.iter())
        .enumerate()
    {
        assert!((d_s - p_s).abs() < 1e-4, "ssm_state[{idx}] diff={}", (d_s - p_s).abs());
    }

    // 3. GGUF prefill must match HF prefill (< 1e-5).
    let mut gguf_state = layer_gguf.new_state()?;
    let mut gguf_scratch = Mamba2Scratch::for_dims(&dims);
    let mut gguf_out = vec![0.0f32; seq_len * dims.hidden_size];
    layer_gguf.forward_prefill(
        &device,
        &x_seq,
        seq_len,
        &mut gguf_state,
        &mut gguf_scratch,
        &mut gguf_out,
    )?;
    for (idx, (&h_v, &g_v)) in pre_out.iter().zip(gguf_out.iter()).enumerate() {
        assert!((h_v - g_v).abs() < 1e-5, "hf vs gguf [{idx}] diff={}", (h_v - g_v).abs());
    }

    Ok(())
}

#[test]
fn extreme_dt_numerical_stability_has_no_nan_or_inf() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let arch = synthetic_nemotron_arch("M");
    let dims = Mamba2Dims {
        hidden_size: arch.hidden_size,
        nheads: arch.ssm_num_heads,
        headdim: arch.ssm_head_dim,
        d_state: arch.ssm_state_size,
        ngroups: arch.ssm_ngroups,
        d_conv: arch.ssm_conv_kernel,
        expand: arch.ssm_expand,
        rms_norm_eps: arch.rms_norm_eps,
        norm_before_gate: false,
    };

    let mut in_proj_w = det_vec(dims.in_proj_dim() * dims.hidden_size, 5, 0.25);
    // Drive `dt` projection rows to extreme +/- 1e12 values while keeping x/B/C realistic.
    let dt_offset = (2 * dims.d_inner() + 2 * dims.ngroups * dims.d_state) * dims.hidden_size;
    for (idx, w) in in_proj_w[dt_offset..].iter_mut().enumerate() {
        *w = if idx % 2 == 0 { 1e10 } else { -1e10 };
    }
    let out_proj_w = det_vec(dims.hidden_size * dims.d_inner(), 6, 0.2);
    let conv_w = det_vec(dims.conv_dim() * dims.d_conv, 7, 0.3);
    // Extreme positive and negative A_log + extreme dt_bias values.
    let a_log = vec![-100.0, -25.0, 25.0, 100.0];
    let d_vec = vec![1.0; dims.nheads];
    let dt_bias = vec![-1e12, -100.0, 100.0, 1e12];
    let norm_w = vec![1.0; dims.d_inner()];

    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("backbone.layers.0.mixer.in_proj.weight", vec![dims.in_proj_dim(), dims.hidden_size], in_proj_w),
            ("backbone.layers.0.mixer.conv1d.weight", vec![dims.conv_dim(), 1, dims.d_conv], conv_w),
            ("backbone.layers.0.mixer.A_log", vec![dims.nheads], a_log),
            ("backbone.layers.0.mixer.D", vec![dims.nheads], d_vec),
            ("backbone.layers.0.mixer.dt_bias", vec![dims.nheads], dt_bias),
            ("backbone.layers.0.mixer.norm.weight", vec![dims.d_inner()], norm_w),
            ("backbone.layers.0.mixer.out_proj.weight", vec![dims.hidden_size, dims.d_inner()], out_proj_w),
        ],
    )?;

    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let store = SafeTensorsStore::open_dir(dir)?;
    let layer = Mamba2Layer::load_from_store(&store, &device, &arch, 0, QuantizationMode::Float)?;
    let mut state = layer.new_state()?;
    let mut scratch = Mamba2Scratch::for_dims(&dims);
    let mut out = vec![0.0f32; dims.hidden_size];

    for scale in [1.0f32, 100.0, -100.0, 1e4, -1e4] {
        let x_in = det_vec(dims.hidden_size, 11, scale);
        layer.forward_decode(&device, &x_in, &mut state, &mut scratch, &mut out)?;
        assert!(out.iter().all(|v| v.is_finite()), "non-finite output for scale={scale}");
        assert!(
            state.conv_state.iter().all(|v| v.is_finite()),
            "non-finite conv_state for scale={scale}"
        );
        assert!(
            state.ssm_state.iter().all(|v| v.is_finite()),
            "non-finite ssm_state for scale={scale}"
        );
    }
    Ok(())
}

#[test]
fn shadow_rollback_and_radix_snapshot_are_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let arch = synthetic_nemotron_arch("M");
    write_synthetic_hf_layer(dir, &arch, 0)?;

    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let store = SafeTensorsStore::open_dir(dir)?;
    let layer = Mamba2Layer::load_from_store(&store, &device, &arch, 0, QuantizationMode::Float)?;
    let dims = layer.dims;

    let mut state = layer.new_state()?;
    let mut scratch = Mamba2Scratch::for_dims(&dims);
    let mut out_a = vec![0.0f32; dims.hidden_size];
    let mut out_b = vec![0.0f32; dims.hidden_size];

    // Advance 3 prefix tokens to populate both conv_state and ssm_state.
    for t in 0..3 {
        let x = det_vec(dims.hidden_size, t + 1, 0.2);
        layer.forward_decode(&device, &x, &mut state, &mut scratch, &mut out_a)?;
    }

    let shadow = Mamba2StateShadow::capture_one(3, &state);
    let expected_conv_bits: Vec<u32> = state.conv_state.iter().map(|v| v.to_bits()).collect();
    let expected_ssm_bits: Vec<u32> = state.ssm_state.iter().map(|v| v.to_bits()).collect();

    // Speculatively advance 4 rejected draft tokens.
    let next_tok = det_vec(dims.hidden_size, 99, 0.25);
    let mut draft_tok = next_tok.clone();
    for step in 0..4 {
        layer.forward_decode(&device, &draft_tok, &mut state, &mut scratch, &mut out_a)?;
        draft_tok = det_vec(dims.hidden_size, 100 + step, 0.3);
    }

    // Roll back to pos=3 and verify bit-exact restoration + identical continuation output.
    shadow.restore_one(&mut state)?;
    let restored_conv_bits: Vec<u32> = state.conv_state.iter().map(|v| v.to_bits()).collect();
    let restored_ssm_bits: Vec<u32> = state.ssm_state.iter().map(|v| v.to_bits()).collect();
    assert_eq!(restored_conv_bits, expected_conv_bits);
    assert_eq!(restored_ssm_bits, expected_ssm_bits);

    layer.forward_decode(&device, &next_tok, &mut state, &mut scratch, &mut out_a)?;

    // Reconstruct from Radix prefix snapshot and verify identical output.
    let radix_blob = shadow.to_radix_snapshot();
    let restored_shadow = Mamba2StateShadow::from_radix_snapshot(3, &[layer.new_state()?], &radix_blob)?;
    let mut radix_state = layer.new_state()?;
    restored_shadow.restore_one(&mut radix_state)?;
    layer.forward_decode(&device, &next_tok, &mut radix_state, &mut scratch, &mut out_b)?;
    assert_eq!(
        out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Clear resets pos and zeroes all buffers.
    let mut mutable_shadow = shadow;
    mutable_shadow.clear();
    assert_eq!(mutable_shadow.pos, 0);
    assert!(mutable_shadow.layers[0].conv_state.iter().all(|&v| v == 0.0));
    assert!(mutable_shadow.layers[0].ssm_state.iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn jamba_mamba_prefix_and_per_channel_d_load_and_run() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let arch = ModelArchConfig {
        model_type: "jamba".to_owned(),
        hidden_size: 8,
        num_hidden_layers: 3,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 4,
        rms_norm_eps: 1e-6,
        layer_types: vec!["mamba".to_owned(), "full_attention".to_owned(), "mamba2".to_owned()],
        ssm_state_size: 4,
        ssm_num_heads: 4,
        ssm_head_dim: 4,
        ssm_ngroups: 2,
        ssm_conv_kernel: 1,
        ssm_expand: 2,
        weight_prefix: "model.".to_owned(),
        ..Default::default()
    };
    assert_eq!(mamba2_layer_indices(&arch), vec![0, 2]);

    let dims = Mamba2Dims {
        hidden_size: 8,
        nheads: 4,
        headdim: 4,
        d_state: 4,
        ngroups: 2,
        d_conv: 1,
        expand: 2,
        rms_norm_eps: 1e-6,
        norm_before_gate: false,
    };
    let in_proj_w = det_vec(dims.in_proj_dim() * dims.hidden_size, 12, 0.05);
    let out_proj_w = det_vec(dims.hidden_size * dims.d_inner(), 13, 0.05);
    let conv_w = det_vec(dims.conv_dim() * dims.d_conv, 14, 0.1);
    let a_log = vec![-0.4, -0.1, 0.2, 0.5];
    let d_per_channel = det_vec(dims.d_inner(), 15, 0.1);
    let dt_bias = vec![0.0; dims.nheads];
    let norm_w = vec![1.0; dims.d_inner()];

    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.layers.2.mamba.in_proj.weight", vec![dims.in_proj_dim(), dims.hidden_size], in_proj_w),
            ("model.layers.2.mamba.conv1d.weight", vec![dims.conv_dim(), 1, dims.d_conv], conv_w),
            ("model.layers.2.mamba.A_log", vec![dims.nheads], a_log),
            ("model.layers.2.mamba.D", vec![dims.d_inner()], d_per_channel),
            ("model.layers.2.mamba.dt_bias", vec![dims.nheads], dt_bias),
            ("model.layers.2.mamba.norm.weight", vec![dims.d_inner()], norm_w),
            ("model.layers.2.mamba.out_proj.weight", vec![dims.hidden_size, dims.d_inner()], out_proj_w),
        ],
    )?;

    let device = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let store = SafeTensorsStore::open_dir(dir)?;
    let layer = Mamba2Layer::load_from_store(&store, &device, &arch, 2, QuantizationMode::Float)?;
    let mut state = layer.new_state()?;
    assert!(state.conv_state.is_empty());

    let mut scratch = Mamba2Scratch::for_dims(&dims);
    let x_seq = det_vec(4 * dims.hidden_size, 21, 0.2);
    let mut out_prefill = vec![0.0f32; 4 * dims.hidden_size];
    layer.forward_prefill(&device, &x_seq, 4, &mut state, &mut scratch, &mut out_prefill)?;
    assert!(out_prefill.iter().all(|v| v.is_finite()));
    Ok(())
}
