//! Integration & unit tests for Frontier Phase 2C primitives (`mHC`, `Engram`, `DSpark`).

use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, QuantizationMode};

use crate::placement::config::ModelArchConfig;
use crate::loader::prism_pack::{O1LookupSpan, O1LookupTable, O1TableKind};
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::frontier::dspark::{DSparkBlockDrafter, DSparkConfig, DSparkState};
use crate::runtime::frontier::engram::{
    EngramConfig, EngramConvSmoother, EngramHashLayout, EngramLayer, EngramProjections,
    EngramRequestState, EngramTable, O1ByteBacking,
};
use crate::runtime::frontier::mhc::{MhcConfig, MhcResidualBlock};
use crate::runtime::linear::LinearLayer;

fn write_test_safetensors(
    path: &std::path::Path,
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

#[test]
fn engram_deterministic_o1_lookup_gating_conv_and_shadow_rollback()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig {
        hidden_size: 4,
        engram_layer_ids: vec![2],
        engram_ngram_size: 4,
        engram_table_dim: 12, // 3 orders (2,3,4-gram) * 2 heads * head_dim 2
        rms_norm_eps: 1e-6,
        bos_token_id: Some(1),
        ..Default::default()
    };
    let cfg = EngramConfig::from_arch(&arch, 2, 2, 2)?;
    assert_eq!(cfg.total_heads(), 6);
    assert_eq!(cfg.head_dim(), 2);

    let rows = 24usize;
    let row_dim = 2usize;
    let mut lookup = O1LookupTable::new();
    let mut raw_bytes = Vec::with_capacity(rows * row_dim * 4);
    for r in 0..rows {
        let offset = raw_bytes.len() as u64;
        let v0 = (r as f32 + 1.0) * 0.1;
        let v1 = -((r as f32 + 1.0) * 0.05);
        raw_bytes.extend_from_slice(&v0.to_le_bytes());
        raw_bytes.extend_from_slice(&v1.to_le_bytes());
        lookup.insert(
            O1TableKind::Engram,
            r as u32,
            O1LookupSpan {
                file_offset: offset,
                byte_len: (row_dim * 4) as u64,
            },
        );
    }
    let table = EngramTable::from_o1_lookup(lookup, row_dim, O1ByteBacking::Host(raw_bytes))?;
    let layout = EngramHashLayout {
        head_vocab_sizes: vec![4; 6],
        head_offsets: (0..6).map(|i| i * 4).collect(),
        multipliers: EngramLayer::default_multipliers(2, 4),
    };

    let mut proj_w = vec![0.0_f32; 4 * 12];
    for r in 0..4 {
        proj_w[r * 12 + r] = 1.0;
    }
    let conv_w = vec![0.25_f32; 4 * 2];
    let layer = EngramLayer::new(
        cfg,
        table,
        layout,
        EngramProjections {
            key_proj: LinearLayer::from_f32(&dev, 4, 12, proj_w.clone(), None, QuantizationMode::Float)?,
            value_proj: LinearLayer::from_f32(&dev, 4, 12, proj_w, None, QuantizationMode::Float)?,
            norm_key: vec![1.0; 4],
            norm_query: vec![1.0; 4],
            conv: Some(EngramConvSmoother {
                norm_conv: vec![1.0; 4],
                conv1d_weight: conv_w,
            }),
        },
    )?;

    let mut state = EngramRequestState::new(&layer);
    let mut embed_a = vec![0.0_f32; 12];
    let mut embed_b = vec![0.0_f32; 12];
    layer.lookup_embedding(42, state.prev_tokens(), &mut embed_a)?;
    layer.lookup_embedding(42, state.prev_tokens(), &mut embed_b)?;
    assert_eq!(embed_a, embed_b, "O(1) Engram lookup must be deterministic");

    let mut h1 = vec![0.5_f32, -0.25, 0.75, -0.5];
    layer.forward_step(&dev, 42, &mut state, &mut h1)?;
    assert!(h1.iter().all(|v| v.is_finite()));
    assert_eq!(state.steps_processed(), 1);

    let shadow = state.capture_shadow();
    let mut h_spec = h1.clone();
    layer.forward_step(&dev, 99, &mut state, &mut h_spec)?;
    layer.forward_step(&dev, 100, &mut state, &mut h_spec)?;
    assert_eq!(state.steps_processed(), 3);

    state.rollback_shadow(&shadow)?;
    assert_eq!(state.steps_processed(), 1);
    let mut h_replay = h1.clone();
    layer.forward_step(&dev, 77, &mut state, &mut h_replay)?;
    let mut state_fresh = EngramRequestState::new(&layer);
    let mut h_fresh = vec![0.5_f32, -0.25, 0.75, -0.5];
    layer.forward_step(&dev, 42, &mut state_fresh, &mut h_fresh)?;
    layer.forward_step(&dev, 77, &mut state_fresh, &mut h_fresh)?;
    for (a, b) in h_replay.iter().zip(h_fresh.iter()) {
        assert!((a - b).abs() < 1e-6, "shadow rollback must match fresh replay");
    }
    Ok(())
}

#[test]
fn safetensors_loads_mhc_and_dspark_from_arch() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let st_path = tmp.path().join("model.safetensors");
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig {
        hidden_size: 4,
        vocab_size: 5,
        mhc_streams: 2,
        mhc_sinkhorn_iters: 20,
        dspark_block_size: 3,
        rms_norm_eps: 1e-6,
        ..Default::default()
    };

    let eye_4 = vec![
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let lm_w = vec![
        0.1, 0.0, 0.0, 0.0,
        0.0, 0.1, 0.0, 0.0,
        4.0, 0.0, 0.0, 0.0,
        0.0, 4.0, 0.0, 0.0,
        0.0, 0.0, 4.0, 0.0,
    ];
    let slot_embeds = vec![
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
    ];
    write_test_safetensors(
        &st_path,
        &[
            ("model.layers.0.mhc.b_pre", vec![2], vec![0.0, 0.0]),
            ("model.layers.0.mhc.b_post", vec![2], vec![0.0, 0.0]),
            ("model.layers.0.mhc.b_res", vec![4], vec![5.0, -5.0, -5.0, 5.0]),
            ("model.dspark.slot_embeds.weight", vec![3, 4], slot_embeds),
            ("model.dspark.norm.weight", vec![4], vec![1.0; 4]),
            ("model.dspark.proj.weight", vec![4, 4], eye_4),
            ("model.dspark.lm_head.weight", vec![5, 4], lm_w),
        ],
    )?;

    let store = SafeTensorsStore::open_file(&st_path)?;
    let mhc = MhcResidualBlock::try_load(&store, &dev, &arch, "model.layers.0.mhc", QuantizationMode::Float)?
        .ok_or("expected mHC block")?;
    assert_eq!(mhc.config(), MhcConfig::from_arch(&arch)?);

    let drafter = DSparkBlockDrafter::try_load(
        &store,
        &dev,
        &arch,
        "model.dspark",
        0.1,
        QuantizationMode::Float,
    )?
    .ok_or("expected DSpark drafter")?;
    assert_eq!(drafter.config(), DSparkConfig::from_arch(&arch, 0.1)?);
    let mut state = DSparkState::new();
    let block = drafter.draft_block(&dev, &[0.1, 0.1, 0.1, 0.1], &mut state)?;
    assert_eq!(block.token_ids(), vec![2, 3, 4]);
    Ok(())
}
