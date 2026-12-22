use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, QuantizationMode};

use super::{
    PrismReader, PrismWriteTensor, compute_weight_content_fingerprint, pack_model_dir_to_prism,
    quant_scheme_name, write_prism_v2,
};

#[test]
fn quant_scheme_name_and_prism_pack_metadata_never_mislabel_nvfp4()
-> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;

    assert_eq!(
        quant_scheme_name(QuantizationMode::Nvfp4Native),
        "nvfp4_native"
    );
    assert_eq!(quant_scheme_name(QuantizationMode::Fp8Native), "fp8_native");
    assert_eq!(
        quant_scheme_name(QuantizationMode::W4Hadamard),
        "w4_hadamard"
    );

    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("m");
    std::fs::create_dir_all(&model_dir)?;
    let header = r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[4,32],"data_offsets":[0,512]}}"#;
    let mut st = std::fs::File::create(model_dir.join("model.safetensors"))?;
    st.write_all(&(header.len() as u64).to_le_bytes())?;
    st.write_all(header.as_bytes())?;
    for i in 0..128 {
        st.write_all(&((i as f32) * 0.01).to_le_bytes())?;
    }
    drop(st);

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let out_w4 = tmp.path().join("packed_w4.prism");
    let meta = pack_model_dir_to_prism(
        &dev,
        &model_dir,
        &out_w4,
        QuantizationMode::Nvfp4Native,
    )?;
    // Actually stored W4Hadamard tensors -> metadata must reflect actual stored encoding
    assert_eq!(meta.quant_scheme, "w4_hadamard");
    assert_eq!(
        PrismReader::open(&out_w4)?.metadata().quant_scheme,
        "w4_hadamard"
    );

    // Model with only embeddings (no quantized linear tensors) must report "float", never "w4_hadamard"
    let float_dir = tmp.path().join("m_float");
    std::fs::create_dir_all(&float_dir)?;
    let f_hdr = r#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,32],"data_offsets":[0,512]}}"#;
    let mut fst = std::fs::File::create(float_dir.join("model.safetensors"))?;
    fst.write_all(&(f_hdr.len() as u64).to_le_bytes())?;
    fst.write_all(f_hdr.as_bytes())?;
    for i in 0..128 {
        fst.write_all(&((i as f32) * 0.01).to_le_bytes())?;
    }
    drop(fst);

    let out_float = tmp.path().join("packed_float.prism");
    let float_meta = pack_model_dir_to_prism(
        &dev,
        &float_dir,
        &out_float,
        QuantizationMode::Nvfp4Native,
    )?;
    assert_eq!(float_meta.quant_scheme, "float");
    assert_eq!(
        PrismReader::open(&out_float)?.metadata().quant_scheme,
        "float"
    );
    Ok(())
}

#[test]
fn prism_weight_fingerprint_detects_single_byte_weight_change_at_identical_file_size()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let mut weights_a = vec![1.0f32; 4 * 32];
    let mut weights_b = weights_a.clone();
    // Flip a single weight value while keeping identical tensor count, shape, and file size.
    weights_b[73] += 0.25;

    let path_a = tmp.path().join("model_a.prism");
    let path_b = tmp.path().join("model_b.prism");
    write_prism_v2(
        &path_a,
        &[PrismWriteTensor::F32 {
            name: "model.layers.0.self_attn.q_proj.weight".to_owned(),
            shape: vec![4, 32],
            data: &weights_a,
        }],
    )?;
    write_prism_v2(
        &path_b,
        &[PrismWriteTensor::F32 {
            name: "model.layers.0.self_attn.q_proj.weight".to_owned(),
            shape: vec![4, 32],
            data: &weights_b,
        }],
    )?;

    assert_eq!(
        std::fs::metadata(&path_a)?.len(),
        std::fs::metadata(&path_b)?.len(),
        "test fixture requires identical .prism file sizes"
    );

    let reader_a = PrismReader::open(&path_a)?;
    let reader_b = PrismReader::open(&path_b)?;
    assert_ne!(
        reader_a.weight_fingerprint(),
        reader_b.weight_fingerprint(),
        "weight_fingerprint must change when weight tensor bytes change at identical size"
    );
    assert_ne!(
        reader_a.metadata().source_sha256,
        reader_b.metadata().source_sha256,
        "embedded source_sha256 must also reflect weight tensor content"
    );
    assert_eq!(
        reader_a.weight_fingerprint(),
        compute_weight_content_fingerprint(&path_a)?
    );
    assert_eq!(
        reader_b.weight_fingerprint(),
        compute_weight_content_fingerprint(&path_b)?
    );

    // Also prove 1-byte raw mutation inside the mapped tensor payload changes fingerprint.
    let mut raw_b_mut = std::fs::read(&path_b)?;
    let entry = reader_b
        .entry("model.layers.0.self_attn.q_proj.weight")
        .ok_or("missing tensor entry")?;
    let byte_idx = entry.data_offset as usize + 17;
    raw_b_mut[byte_idx] ^= 0x01;
    let path_b_mut = tmp.path().join("model_b_mut.prism");
    std::fs::write(&path_b_mut, &raw_b_mut)?;
    assert_eq!(
        std::fs::metadata(&path_b)?.len(),
        std::fs::metadata(&path_b_mut)?.len()
    );
    assert_ne!(
        compute_weight_content_fingerprint(&path_b)?,
        compute_weight_content_fingerprint(&path_b_mut)?
    );
    weights_a[0] = 1.0;
    Ok(())
}

#[test]
fn streaming_row_chunked_quantization_is_bit_identical_and_bounded()
-> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;

    use crate::loader::safetensors::SafeTensorsStore;

    use super::{
        DEFAULT_GROUP_SIZE, DEFAULT_WHT_BLOCK_SIZE, STREAMING_QUANT_CHUNK_BUDGET_BYTES,
        STREAMING_QUANT_MAX_CHUNK_ROWS, quantize_matrix_w4_hadamard,
        quantize_matrix_w8_hadamard, streaming_quant_chunk_rows,
    };

    // Working F32 chunk buffer must stay strictly <= 16 MiB (and <= 256 rows).
    for in_dim in [32usize, 128, 4096, 8192, 32_768, 131_072] {
        let chunk_rows = streaming_quant_chunk_rows(in_dim);
        assert!(chunk_rows >= 1);
        assert!(chunk_rows <= STREAMING_QUANT_MAX_CHUNK_ROWS);
        assert!(
            chunk_rows * in_dim * std::mem::size_of::<f32>()
                <= STREAMING_QUANT_CHUNK_BUDGET_BYTES
        );
    }

    // 600 rows exercises 3 chunks (256 + 256 + 88); two tensors test WHT=128 and WHT=32.
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("chunked_model");
    std::fs::create_dir_all(&model_dir)?;

    let out_a = 600usize;
    let in_a = 128usize;
    let out_b = 300usize;
    let in_b = 96usize;
    let bytes_a = out_a * in_a * 4;
    let bytes_b = out_b * in_b * 4;
    let header = format!(
        "{{\"model.layers.0.self_attn.q_proj.weight\":{{\"dtype\":\"F32\",\"shape\":[{out_a},{in_a}],\"data_offsets\":[0,{bytes_a}]}},\"model.layers.0.mlp.down_proj.weight\":{{\"dtype\":\"F32\",\"shape\":[{out_b},{in_b}],\"data_offsets\":[{bytes_a},{}]}}}}",
        bytes_a + bytes_b
    );
    let mut st = std::fs::File::create(model_dir.join("model.safetensors"))?;
    st.write_all(&(header.len() as u64).to_le_bytes())?;
    st.write_all(header.as_bytes())?;
    for r in 0..out_a {
        for c in 0..in_a {
            let val = (((r * 131 + c * 17) % 251) as f32 - 125.0) * 0.037;
            st.write_all(&val.to_le_bytes())?;
        }
    }
    for r in 0..out_b {
        for c in 0..in_b {
            let val = (((r * 97 + c * 29) % 199) as f32 - 99.0) * 0.051;
            st.write_all(&val.to_le_bytes())?;
        }
    }
    drop(st);

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let store = SafeTensorsStore::open_dir(&model_dir)?;
    let (_, full_a) = store.read_f32("model.layers.0.self_attn.q_proj.weight")?;
    let (_, full_b) = store.read_f32("model.layers.0.mlp.down_proj.weight")?;

    // W8 bit-identical check
    let prism_w8 = tmp.path().join("stream_w8.prism");
    pack_model_dir_to_prism(&dev, &model_dir, &prism_w8, QuantizationMode::W8HadamardAuto)?;
    let r8 = PrismReader::open(&prism_w8)?;
    for (tname, full, out_d, in_d) in [
        ("model.layers.0.self_attn.q_proj.weight", &full_a, out_a, in_a),
        ("model.layers.0.mlp.down_proj.weight", &full_b, out_b, in_b),
    ] {
        let expected = quantize_matrix_w8_hadamard(
            &dev,
            out_d,
            in_d,
            full,
            DEFAULT_GROUP_SIZE,
            DEFAULT_WHT_BLOCK_SIZE,
        )?;
        let actual = r8.read_w8_matrix(tname)?;
        assert_eq!(actual.wht_block_size, expected.wht_block_size);
        assert_eq!(actual.group_size, expected.group_size);
        assert_eq!(actual.weights_q8, expected.weights_q8);
        let actual_bits: Vec<u32> = actual.scales.iter().map(|v| v.to_bits()).collect();
        let expected_bits: Vec<u32> = expected.scales.iter().map(|v| v.to_bits()).collect();
        assert_eq!(actual_bits, expected_bits);
    }

    // W4 bit-identical check
    let prism_w4 = tmp.path().join("stream_w4.prism");
    pack_model_dir_to_prism(&dev, &model_dir, &prism_w4, QuantizationMode::W4Hadamard)?;
    let r4 = PrismReader::open(&prism_w4)?;
    for (tname, full, out_d, in_d) in [
        ("model.layers.0.self_attn.q_proj.weight", &full_a, out_a, in_a),
        ("model.layers.0.mlp.down_proj.weight", &full_b, out_b, in_b),
    ] {
        let expected = quantize_matrix_w4_hadamard(
            &dev,
            out_d,
            in_d,
            full,
            DEFAULT_GROUP_SIZE,
            DEFAULT_WHT_BLOCK_SIZE,
        )?;
        let actual = r4.read_w4_matrix(tname)?;
        assert_eq!(actual.wht_block_size, expected.wht_block_size);
        assert_eq!(actual.group_size, expected.group_size);
        assert_eq!(actual.weights_q4_packed, expected.weights_q4_packed);
        let actual_bits: Vec<u32> = actual.scales.iter().map(|v| v.to_bits()).collect();
        let expected_bits: Vec<u32> = expected.scales.iter().map(|v| v.to_bits()).collect();
        assert_eq!(actual_bits, expected_bits);
    }
    Ok(())
}

#[test]
fn pack_model_dir_to_prism_forbids_gguf_checkpoints() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let gguf_dir = tmp.path().join("gguf_model");
    std::fs::create_dir_all(&gguf_dir)?;
    std::fs::write(gguf_dir.join("model-Q4_K_M.gguf"), b"GGUF")?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let out_prism = tmp.path().join("forbidden.prism");
    let err = pack_model_dir_to_prism(
        &dev,
        &gguf_dir,
        &out_prism,
        QuantizationMode::W8HadamardAuto,
    )
    .err()
    .ok_or("packing GGUF to .prism must fail fast")?;
    assert!(
        err.to_string().contains(".prism is reserved exclusively for Safetensors"),
        "unexpected error: {err}"
    );
    assert!(!out_prism.exists());

    let cache_dir = tmp.path().join("cache");
    let cache_err = super::ensure_or_pack_prism_cache(
        &dev,
        &gguf_dir,
        &cache_dir,
        10,
        QuantizationMode::Auto,
    )
    .err()
    .ok_or("ensure_or_pack_prism_cache on GGUF must fail fast")?;
    assert!(
        cache_err
            .to_string()
            .contains(".prism is reserved exclusively for Safetensors"),
        "unexpected cache error: {cache_err}"
    );
    Ok(())
}

fn write_multi_tensor_safetensors(dir: &std::path::Path, count: usize) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    std::fs::create_dir_all(dir)?;
    let names = ["q_proj", "k_proj", "v_proj", "o_proj"];
    let mut hdr = String::from("{");
    for (i, tname) in names.iter().enumerate().take(count) {
        if i > 0 {
            hdr.push(',');
        }
        let (s, e) = (i * 512, (i + 1) * 512);
        hdr.push_str(&format!(
            "\"model.layers.0.self_attn.{tname}.weight\":{{\"dtype\":\"F32\",\"shape\":[4,32],\"data_offsets\":[{s},{e}]}}"
        ));
    }
    hdr.push('}');
    let mut st = std::fs::File::create(dir.join("model.safetensors"))?;
    st.write_all(&(hdr.len() as u64).to_le_bytes())?;
    st.write_all(hdr.as_bytes())?;
    for i in 0..(count * 128) {
        st.write_all(&((i as f32) * 0.01).to_le_bytes())?;
    }
    Ok(())
}

#[test]
fn pack_model_dir_to_prism_with_options_reports_monotonic_progress()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::{Arc, Mutex};
    use super::{PackOptions, PackProgress, pack_model_dir_to_prism_with_options};

    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("multi_tensor_model");
    write_multi_tensor_safetensors(&model_dir, 4)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let out_prism = tmp.path().join("out_progress.prism");
    let events: Arc<Mutex<Vec<PackProgress>>> = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);
    pack_model_dir_to_prism_with_options(
        &dev,
        &model_dir,
        &out_prism,
        QuantizationMode::W8HadamardAuto,
        PackOptions {
            progress: Some(Arc::new(move |p| {
                if let Ok(mut g) = events_cb.lock() {
                    g.push(p);
                }
            })),
            cancel: None,
        },
    )?;
    let recorded = events.lock().map_err(|_| "progress mutex poisoned")?.clone();
    assert_eq!(recorded.len(), 5);
    assert_eq!(recorded[0], PackProgress { bytes_processed: 0, total_bytes: 2048, tensors_done: 0, total_tensors: 4 });
    for w in recorded.windows(2) {
        assert!(w[1].bytes_processed >= w[0].bytes_processed && w[1].tensors_done >= w[0].tensors_done);
    }
    assert_eq!(recorded.last().copied(), Some(PackProgress { bytes_processed: 2048, total_bytes: 2048, tensors_done: 4, total_tensors: 4 }));
    assert!(recorded[1].bytes_processed * 100 / recorded[1].total_bytes > 5);
    assert!(out_prism.is_file());
    Ok(())
}

#[test]
fn pack_model_dir_to_prism_with_options_cancels_cleanly_without_dirty_artifacts()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use super::{PackOptions, pack_model_dir_to_prism_with_options};

    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("cancel_model");
    write_multi_tensor_safetensors(&model_dir, 3)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&out_dir)?;
    let out_prism = out_dir.join("cancelled.prism");
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_cb = Arc::clone(&cancel);
    let err = pack_model_dir_to_prism_with_options(
        &dev,
        &model_dir,
        &out_prism,
        QuantizationMode::W8HadamardAuto,
        PackOptions {
            progress: Some(Arc::new(move |p| {
                if p.tensors_done >= 1 {
                    cancel_cb.store(true, Ordering::Release);
                }
            })),
            cancel: Some(Arc::clone(&cancel)),
        },
    )
    .err()
    .ok_or("mid-pack cancellation must return InferError::Cancelled")?;
    assert!(matches!(err, crate::error::InferError::Cancelled), "got {err:?}");
    assert!(!out_prism.exists());
    for entry in std::fs::read_dir(&out_dir)? {
        let fname = entry?.file_name().to_string_lossy().into_owned();
        assert!(!fname.contains(".tmp."), "dirty temp file remained: {fname}");
    }
    Ok(())
}

fn write_bf16_safetensors_fixture(
    dir: &std::path::Path,
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<(), Box<dyn std::error::Error>> {
    use half::bf16;
    std::fs::create_dir_all(dir)?;
    let mut header = String::from("{");
    let mut payload = Vec::new();
    for (i, (name, shape, vals)) in tensors.iter().enumerate() {
        let start = payload.len();
        for &v in *vals {
            payload.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        let end = payload.len();
        if i > 0 {
            header.push(',');
        }
        let shape_json = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{shape_json}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    header.push('}');
    let mut raw = Vec::with_capacity(8 + header.len() + payload.len());
    raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), raw)?;
    Ok(())
}

#[test]
fn prism_packs_and_reads_5d_vision_and_qwen4_special_tensors_losslessly()
-> Result<(), Box<dyn std::error::Error>> {
    use super::PrismTensorEncoding;
    use crate::loader::safetensors::SafeTensorsStore;

    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("qwen4_mini");

    let patch_5d: Vec<f32> = (0..(2 * 3 * 2 * 4 * 4))
        .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
        .collect();
    let vis_qkv: Vec<f32> = (0..(24 * 32))
        .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
        .collect();
    let ple_shard: Vec<f32> = (0..(16 * 32))
        .map(|i| ((i % 29) as f32 - 14.0) * 0.5)
        .collect();
    let hc_down: Vec<f32> = (0..(4 * 32))
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let qsa_qk: Vec<f32> = (0..(32 * 32))
        .map(|i| ((i % 11) as f32 - 5.0) * 0.125)
        .collect();
    let q_proj: Vec<f32> = (0..(32 * 64))
        .map(|i| ((i % 17) as f32 - 8.0) * 0.0625)
        .collect();
    let rank7_vals: Vec<f32> = vec![1.0, -2.0, 3.5, 4.25];

    write_bf16_safetensors_fixture(
        &model_dir,
        &[
            ("visual.patch_embed.proj.weight", &[2, 3, 2, 4, 4], &patch_5d),
            ("visual.blocks.0.attn.qkv.weight", &[24, 32], &vis_qkv),
            (
                "model.language_model.layers.1.ple.shards.0.weight",
                &[16, 32],
                &ple_shard,
            ),
            (
                "model.language_model.layers.0.attn_hyper_connection.input_mix_down.weight",
                &[4, 32],
                &hc_down,
            ),
            (
                "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
                &[32, 32],
                &qsa_qk,
            ),
            (
                "model.language_model.layers.0.self_attn.q_proj.weight",
                &[32, 64],
                &q_proj,
            ),
            ("visual.aux_rank7.weight", &[1, 1, 2, 1, 1, 2, 1], &rank7_vals),
        ],
    )?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let out_prism = tmp.path().join("qwen4_mini.prism");
    let meta = pack_model_dir_to_prism(&dev, &model_dir, &out_prism, QuantizationMode::W4Hadamard)?;
    assert_eq!(meta.quant_scheme, "w4_hadamard");

    let reader = PrismReader::open(&out_prism)?;
    let patch_entry = reader
        .entry("visual.patch_embed.proj.weight")
        .ok_or("missing 5D visual.patch_embed.proj.weight")?;
    assert_eq!(patch_entry.shape, vec![2, 3, 2, 4, 4]);
    assert_eq!(patch_entry.encoding, PrismTensorEncoding::Bf16);
    let (read_shape, read_vals) = reader.read_f32("visual.patch_embed.proj.weight")?;
    assert_eq!(read_shape, vec![2, 3, 2, 4, 4]);
    assert_eq!(read_vals.len(), patch_5d.len());
    for (&got, &want) in read_vals.iter().zip(patch_5d.iter()) {
        assert!((got - want).abs() < 1e-2, "5D mismatch: got={got} want={want}");
    }

    let rank7_entry = reader
        .entry("visual.aux_rank7.weight")
        .ok_or("missing rank-7 tensor")?;
    assert_eq!(rank7_entry.shape, vec![1, 1, 2, 1, 1, 2, 1]);

    // Special Qwen4 & Vision tensors must stay unquantized BF16 so read_f32 / open_row_reader work.
    for unquant in [
        "visual.blocks.0.attn.qkv.weight",
        "model.language_model.layers.1.ple.shards.0.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_down.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
    ] {
        let entry = reader.entry(unquant).ok_or(format!("missing {unquant}"))?;
        assert_eq!(
            entry.encoding,
            PrismTensorEncoding::Bf16,
            "{unquant} must stay unquantized BF16"
        );
    }
    // Regular LLM 2D projections must still be quantized to W4Hadamard.
    let q_entry = reader
        .entry("model.language_model.layers.0.self_attn.q_proj.weight")
        .ok_or("missing q_proj")?;
    assert_eq!(q_entry.encoding, PrismTensorEncoding::W4Hadamard);

    // End-to-end SafeTensorsStore::from_prism + PLE row reader verification.
    let store = SafeTensorsStore::from_prism(PrismReader::open(&out_prism)?, &out_prism)?;
    let row_reader = store.open_row_reader("model.language_model.layers.1.ple.shards.0.weight")?;
    let mut row_out = vec![0.0_f32; 32];
    row_reader.read_row_into(5, &mut row_out)?;
    for (col, &got) in row_out.iter().enumerate() {
        let want = ple_shard[5 * 32 + col];
        assert!((got - want).abs() < 1e-2, "PLE row5 col{col}: got={got} want={want}");
    }
    Ok(())
}

#[test]
fn prism_pack_rejects_rank_above_seven_fast() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("rank8");
    write_bf16_safetensors_fixture(
        &model_dir,
        &[("too_deep.weight", &[1, 1, 1, 1, 1, 1, 1, 2], &[1.0, 2.0])],
    )?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let out_prism = tmp.path().join("rank8.prism");
    let err = pack_model_dir_to_prism(&dev, &model_dir, &out_prism, QuantizationMode::W4Hadamard)
        .err()
        .ok_or("rank-8 tensor must be rejected")?;
    assert!(
        matches!(err, crate::error::InferError::InvalidArtifact(_)),
        "expected InvalidArtifact, got {err:?}"
    );
    assert!(!out_prism.exists());
    Ok(())
}
