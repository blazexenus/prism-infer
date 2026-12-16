use prism_hal::{HalDevice, HalStateKind};
use prism_protocol::{AccelBackend, QuantizationMode};

use crate::placement::config::ModelArchConfig;
use crate::loader::gguf::GgufStore;
use crate::loader::safetensors::SafeTensorsStore;

use super::dsa::{DsaIndexerCache, DsaIndexerConfig, DsaIndexerWeights, DsaSparseIndexer};
use super::loader::MlaLayer;
use super::{
    MlaAttentionBlock, MlaConfig, MlaLatentCache, MlaOutputLora, MlaProjectionWeights,
    TreeVerifyMask, gemm_row,
};

fn det_vec(len: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * scale + bias)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn write_safetensors_f32(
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

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_gguf_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_gguf_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(buf, v);
}

fn push_gguf_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_gguf_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_gguf_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
    push_gguf_str(buf, k);
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.push(u8::from(v));
}

fn write_gguf_f32(
    path: &std::path::Path,
    kvs: &[(&str, u32)],
    arch: &str,
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&((kvs.len() + 2) as u64).to_le_bytes());
    push_gguf_kv_str(&mut buf, "general.architecture", arch);
    push_gguf_kv_bool(&mut buf, &format!("{arch}.rope.is_neox"), true);
    for &(k, v) in kvs {
        push_gguf_kv_u32(&mut buf, k, v);
    }

    let mut payload = Vec::new();
    for &(name, gguf_dims, data) in tensors {
        let rel_offset = payload.len() as u64;
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        while !payload.len().is_multiple_of(32) {
            payload.push(0);
        }
        push_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(gguf_dims.len() as u32).to_le_bytes());
        for &d in gguf_dims {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGML F32
        buf.extend_from_slice(&rel_offset.to_le_bytes());
    }
    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    buf.extend_from_slice(&payload);
    std::fs::write(path, buf)?;
    Ok(())
}

#[test]
fn weight_absorption_matches_uncompressed_decode_within_1e4()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    for q_lora_rank in [None, Some(6)] {
        let cfg = MlaConfig {
            hidden_size: 12,
            num_heads: 3,
            kv_lora_rank: 5,
            q_lora_rank,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 4,
            v_head_dim: 4,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
        };
        let q_in = q_lora_rank.unwrap_or(cfg.hidden_size);
        let weights = MlaProjectionWeights {
            w_dq: q_lora_rank.map(|r| det_vec(r * cfg.hidden_size, 0.04, 0.01)),
            q_a_layernorm: q_lora_rank.map(|r| vec![1.05; r]),
            w_uq: det_vec(cfg.num_heads * cfg.qk_head_dim() * q_in, 0.03, -0.01),
            w_dkv_kr: det_vec(cfg.latent_slot_dim() * cfg.hidden_size, 0.04, 0.005),
            kv_a_layernorm: vec![0.95; cfg.kv_lora_rank],
            w_ukv: det_vec(
                cfg.num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim) * cfg.kv_lora_rank,
                0.035,
                0.002,
            ),
            w_o: det_vec(cfg.hidden_size * cfg.num_heads * cfg.v_head_dim, 0.025, -0.004),
        };
        let block = MlaAttentionBlock::new(cfg, weights)?;
        let mut cache_abs = MlaLatentCache::new(16, cfg.kv_lora_rank, cfg.qk_rope_head_dim, true)?;
        let mut cache_ref = MlaLatentCache::new(16, cfg.kv_lora_rank, cfg.qk_rope_head_dim, true)?;

        for step in 0..5 {
            let hidden = det_vec(cfg.hidden_size, 0.09, (step as f32) * 0.05);
            let out_abs = block.forward_decode_step(&dev, &hidden, &mut cache_abs)?;
            let out_ref = block.forward_decode_uncompressed_step(&dev, &hidden, &mut cache_ref)?;
            let diff = max_abs_diff(&out_abs, &out_ref);
            assert!(
                diff < 1e-4,
                "q_lora={q_lora_rank:?} step={step} absorbed vs uncompressed diff={diff}"
            );
        }
    }
    Ok(())
}

#[test]
fn o_lora_rank_low_rank_output_matches_factored_dense_o_proj()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cfg = MlaConfig {
        hidden_size: 8,
        num_heads: 2,
        kv_lora_rank: 4,
        q_lora_rank: Some(4),
        qk_nope_head_dim: 3,
        qk_rope_head_dim: 2,
        v_head_dim: 3,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
    };
    let v_total = cfg.num_heads * cfg.v_head_dim;
    let o_rank = 3;
    let w_oa = det_vec(o_rank * v_total, 0.05, 0.01);
    let w_ob = det_vec(cfg.hidden_size * o_rank, 0.05, -0.01);

    // Build explicit W_O = W_OB * W_OA
    let mut w_o_dense = vec![0.0_f32; cfg.hidden_size * v_total];
    for r in 0..cfg.hidden_size {
        for c in 0..v_total {
            let mut acc = 0.0_f32;
            for k in 0..o_rank {
                acc += w_ob[r * o_rank + k] * w_oa[k * v_total + c];
            }
            w_o_dense[r * v_total + c] = acc;
        }
    }

    let base_weights = MlaProjectionWeights {
        w_dq: Some(det_vec(4 * cfg.hidden_size, 0.03, 0.0)),
        q_a_layernorm: Some(vec![1.0; 4]),
        w_uq: det_vec(cfg.num_heads * cfg.qk_head_dim() * 4, 0.03, 0.0),
        w_dkv_kr: det_vec(cfg.latent_slot_dim() * cfg.hidden_size, 0.03, 0.0),
        kv_a_layernorm: vec![1.0; cfg.kv_lora_rank],
        w_ukv: det_vec(
            cfg.num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim) * cfg.kv_lora_rank,
            0.03,
            0.0,
        ),
        w_o: w_o_dense,
    };

    let dense_block = MlaAttentionBlock::new(cfg, base_weights.clone())?;
    let olora_block = MlaAttentionBlock::new_with_o_lora(
        cfg,
        MlaProjectionWeights { w_o: Vec::new(), ..base_weights },
        Some(MlaOutputLora {
            rank: o_rank,
            w_oa,
            w_ob,
        }),
    )?;
    assert_eq!(olora_block.o_lora_rank(), Some(o_rank));

    let mut c_dense = MlaLatentCache::new(8, cfg.kv_lora_rank, cfg.qk_rope_head_dim, true)?;
    let mut c_olora = MlaLatentCache::new(8, cfg.kv_lora_rank, cfg.qk_rope_head_dim, true)?;
    for step in 0..4 {
        let hidden = det_vec(cfg.hidden_size, 0.08, (step as f32) * 0.04);
        let y_dense = dense_block.forward_decode_step(&dev, &hidden, &mut c_dense)?;
        let y_olora = olora_block.forward_decode_step(&dev, &hidden, &mut c_olora)?;
        let diff = max_abs_diff(&y_dense, &y_olora);
        assert!(diff < 1e-4, "o_lora step={step} diff={diff}");
    }
    Ok(())
}

#[test]
fn dsa_csa_multi_scale_pooling_topk_and_tree_verify_mask_work()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cfg = DsaIndexerConfig {
        hidden_size: 8,
        q_lora_rank: None,
        index_n_heads: 2,
        index_head_dim: 4,
        index_topk: 4,
        rope_dim: 4,
        compress_ratios: vec![1, 4],
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        rope_interleaved: false,
    };
    let weights = DsaIndexerWeights::from_f32_parts(
        &dev,
        &cfg,
        det_vec(cfg.index_n_heads * cfg.index_head_dim * cfg.hidden_size, 0.05, 0.02),
        det_vec(cfg.index_head_dim * cfg.hidden_size, 0.05, 0.01),
        Some(det_vec(cfg.index_n_heads * cfg.hidden_size, 0.04, 0.03)),
        Some(vec![1.0; cfg.index_head_dim]),
        Some(vec![0.0; cfg.index_head_dim]),
    )?;
    let indexer = DsaSparseIndexer::new(cfg.clone(), weights)?;

    let mut idx_cache = DsaIndexerCache::new(32, cfg.index_head_dim, true)?;
    for pos in 0..12 {
        let h = det_vec(cfg.hidden_size, 0.1, (pos as f32) * 0.03);
        let k = indexer.project_key(&dev, &h, pos)?;
        idx_cache.append_key(&k)?;
    }

    let pooled_4 = DsaSparseIndexer::pool_blocks(&idx_cache, 12, 4);
    assert_eq!(pooled_4.len(), 3);
    assert_eq!((pooled_4[0].0, pooled_4[0].1), (0, 4));
    assert_eq!((pooled_4[2].0, pooled_4[2].1), (8, 12));

    let query_h = det_vec(cfg.hidden_size, 0.12, 0.05);
    let sel = indexer.select_topk(&dev, &query_h, None, 11, &idx_cache, 12)?;
    assert_eq!(sel.selected_tokens.len(), cfg.index_topk);
    assert!(sel.selected_tokens.contains(&11), "current query pos must stay selected");
    assert!(sel.selected_blocks.iter().any(|b| b.ratio == 4));
    assert!(sel.selected_tokens.windows(2).all(|w| w[0] < w[1]));

    // Multi-branch TreeVerifyMask: 0 -> {1, 2}, 1 -> 3, 2 -> 4
    let mask = TreeVerifyMask::from_parents(&[None, Some(0), Some(0), Some(1), Some(2)])?;
    let tree_len = mask.tree_len();
    let tree_h = det_vec(tree_len * cfg.hidden_size, 0.07, 0.02);
    let mut tree_k = Vec::with_capacity(tree_len * cfg.index_head_dim);
    for i in 0..tree_len {
        let h_i = &tree_h[i * cfg.hidden_size..(i + 1) * cfg.hidden_size];
        tree_k.extend_from_slice(&indexer.project_key(&dev, h_i, 12 + mask.depths()[i])?);
    }
    let tree_sel = indexer.select_for_tree(&dev, &tree_h, None, &idx_cache, &tree_k, &mask)?;
    assert_eq!(tree_sel.len(), tree_len);
    assert_eq!(tree_sel[3].tree_ancestors, vec![0, 1, 3]);
    assert_eq!(tree_sel[4].tree_ancestors, vec![0, 2, 4]);
    assert!(!tree_sel[3].tree_ancestors.contains(&2));
    assert!(tree_sel[3].prefix_tokens.len() + tree_sel[3].tree_ancestors.len() <= cfg.index_topk);

    idx_cache.rollback_to(&dev, 6)?;
    assert_eq!(idx_cache.seq_len(), 6);
    idx_cache.release(&dev);
    assert_eq!(idx_cache.seq_len(), 0);
    Ok(())
}

#[test]
fn latent_cache_compression_ratio_snapshot_rollback_and_zeroing()
-> Result<(), Box<dyn std::error::Error>> {
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let cache = MlaLatentCache::new(16, 512, 64, true)?;
    assert_eq!(cache.state_kind(), HalStateKind::MlaLatent);
    // Standard DeepSeek-V3 MHA equivalent: 2 * 128 * 128 = 32768 vs latent 512 + 64 = 576 (~56.8x)
    assert!(cache.compression_ratio(128, 128) > 50.0);

    let mut small = MlaLatentCache::new(16, 4, 2, true)?;
    small.append_token(&[1.0, 2.0, 3.0, 4.0], &[0.5, -0.5])?;
    small.append_token(&[5.0, 6.0, 7.0, 8.0], &[1.5, -1.5])?;
    let snap = small.snapshot();

    small.append_token(&[9.0, 9.0, 9.0, 9.0], &[2.0, 2.0])?;
    assert_eq!(small.seq_len(), 3);
    small.restore(&dev, &snap)?;
    assert_eq!(small.seq_len(), 2);
    assert_eq!(small.c_kv[8..12], [0.0; 4]);
    assert_eq!(small.k_rope[4..6], [0.0; 2]);

    small.rollback_to(&dev, 1)?;
    assert_eq!(small.seq_len(), 1);
    assert_eq!(small.latent_at(0), Some((&[1.0, 2.0, 3.0, 4.0][..], &[0.5, -0.5][..])));
    assert!(small.latent_at(1).is_none());

    small.release(&dev);
    assert_eq!(small.seq_len(), 0);
    assert!(small.c_kv.iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn mla_layer_loads_from_hf_safetensors_and_runs_prefill_decode_tree_verify()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let cfg_json = r#"{
        "model_type": "deepseek_v4",
        "architectures": ["DeepseekV4ForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "kv_lora_rank": 4,
        "q_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 2,
        "o_lora_rank": 3,
        "index_n_heads": 2,
        "index_head_dim": 4,
        "index_topk": 4,
        "compress_ratios": [1, 2]
    }"#;
    std::fs::write(dir.join("config.json"), cfg_json)?;

    let h = 8usize;
    let nh = 2usize;
    let kv_r = 4usize;
    let q_r = 4usize;
    let qk_hd = 4usize;
    let v_hd = 2usize;
    let o_r = 3usize;
    let idx_nh = 2usize;
    let idx_hd = 4usize;

    write_safetensors_f32(
        &dir.join("model.safetensors"),
        &[
            ("model.layers.0.self_attn.q_a_proj.weight", vec![q_r, h], det_vec(q_r * h, 0.04, 0.01)),
            ("model.layers.0.self_attn.q_a_layernorm.weight", vec![q_r], vec![1.0; q_r]),
            ("model.layers.0.self_attn.q_b_proj.weight", vec![nh * qk_hd, q_r], det_vec(nh * qk_hd * q_r, 0.04, 0.0)),
            ("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", vec![kv_r + 2, h], det_vec((kv_r + 2) * h, 0.04, 0.0)),
            ("model.layers.0.self_attn.kv_a_layernorm.weight", vec![kv_r], vec![1.0; kv_r]),
            ("model.layers.0.self_attn.kv_b_proj.weight", vec![nh * (2 + v_hd), kv_r], det_vec(nh * (2 + v_hd) * kv_r, 0.04, 0.0)),
            ("model.layers.0.self_attn.o_a_proj.weight", vec![o_r, nh * v_hd], det_vec(o_r * nh * v_hd, 0.04, 0.0)),
            ("model.layers.0.self_attn.o_b_proj.weight", vec![h, o_r], det_vec(h * o_r, 0.04, 0.0)),
            ("model.layers.0.self_attn.indexer.wq_b.weight", vec![idx_nh * idx_hd, q_r], det_vec(idx_nh * idx_hd * q_r, 0.05, 0.02)),
            ("model.layers.0.self_attn.indexer.wk.weight", vec![idx_hd, h], det_vec(idx_hd * h, 0.05, 0.01)),
            ("model.layers.0.self_attn.indexer.weights_proj.weight", vec![idx_nh, h], det_vec(idx_nh * h, 0.04, 0.02)),
            ("model.layers.0.self_attn.indexer.k_norm.weight", vec![idx_hd], vec![1.0; idx_hd]),
            ("model.layers.0.self_attn.indexer.k_norm.bias", vec![idx_hd], vec![0.0; idx_hd]),
        ],
    )?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let store = SafeTensorsStore::open_dir(dir)?;
    let layer = MlaLayer::load_from_store(&store, &dev, &arch, 0, QuantizationMode::Float)?;
    assert_eq!(layer.block().o_lora_rank(), Some(o_r));
    assert!(layer.indexer().is_some());

    let seq_hidden = det_vec(6 * h, 0.08, 0.02);
    let mut cache_pf = MlaLatentCache::new(32, kv_r, 2, true)?;
    let mut ic_pf = DsaIndexerCache::new(32, idx_hd, true)?;
    let out_pf = layer.forward_prefill(&dev, &seq_hidden, 6, &mut cache_pf, Some(&mut ic_pf))?;
    assert_eq!(out_pf.len(), 6 * h);

    let mut cache_dc = MlaLatentCache::new(32, kv_r, 2, true)?;
    let mut ic_dc = DsaIndexerCache::new(32, idx_hd, true)?;
    for t in 0..6 {
        let out_t = layer.forward_decode_step(
            &dev,
            &seq_hidden[t * h..(t + 1) * h],
            &mut cache_dc,
            Some(&mut ic_dc),
        )?;
        assert!(max_abs_diff(&out_t, &out_pf[t * h..(t + 1) * h]) < 1e-6);
    }

    let mask = TreeVerifyMask::from_parents(&[None, Some(0), Some(0), Some(1)])?;
    let tree_hidden = det_vec(mask.tree_len() * h, 0.06, -0.01);
    let tree_out = layer.forward_tree_verify(&dev, &tree_hidden, &mask, &mut cache_dc, Some(&ic_dc))?;
    assert_eq!(tree_out.len(), mask.tree_len() * h);
    assert!(tree_out.iter().all(|v| v.is_finite()));
    assert_eq!(cache_dc.seq_len(), 6, "tree verify must roll back cache to committed prefix");
    Ok(())
}

#[test]
fn mla_layer_loads_from_gguf_mapped_deepseek_v2_lite_names()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("deepseek_v2_lite.gguf");
    let h = 8usize;
    let nh = 2usize;
    let kv_r = 4usize;
    let nope = 2usize;
    let rope = 2usize;
    let v_hd = 2usize;

    let w_q = det_vec(nh * (nope + rope) * h, 0.03, 0.01);
    let w_kv_a = det_vec((kv_r + rope) * h, 0.03, 0.0);
    let kv_norm = vec![1.0_f32; kv_r];
    let w_kv_b = det_vec(nh * (nope + v_hd) * kv_r, 0.03, 0.0);
    let w_o = det_vec(h * nh * v_hd, 0.03, -0.01);

    write_gguf_f32(
        &gguf_path,
        &[
            ("deepseek2.block_count", 1),
            ("deepseek2.embedding_length", h as u32),
            ("deepseek2.attention.head_count", nh as u32),
            ("deepseek2.attention.head_count_kv", nh as u32),
            ("deepseek2.attention.kv_lora_rank", kv_r as u32),
            ("deepseek2.attention.qk_nope_head_dim", nope as u32),
            ("deepseek2.attention.qk_rope_head_dim", rope as u32),
            ("deepseek2.attention.v_head_dim", v_hd as u32),
            ("deepseek2.context_length", 64),
            ("deepseek2.vocab_size", 32),
        ],
        "deepseek2",
        &[
            ("blk.0.attn_q.weight", &[h, nh * (nope + rope)], &w_q),
            ("blk.0.attn_kv_a_mqa.weight", &[h, kv_r + rope], &w_kv_a),
            ("blk.0.attn_kv_a_norm.weight", &[kv_r], &kv_norm),
            ("blk.0.attn_kv_b.weight", &[kv_r, nh * (nope + v_hd)], &w_kv_b),
            ("blk.0.attn_output.weight", &[nh * v_hd, h], &w_o),
        ],
    )?;

    let gguf = GgufStore::open(&gguf_path)?;
    let arch = ModelArchConfig::from_gguf(&gguf)?;
    assert!(arch.is_mla());
    assert_eq!(arch.q_lora_rank, 0);

    let store = SafeTensorsStore::open_file(&gguf_path)?;
    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let layer = MlaLayer::load_from_store(&store, &dev, &arch, 0, QuantizationMode::Float)?;
    assert!(layer.block().config().q_lora_rank.is_none());
    assert!(layer.indexer().is_none());

    let mut cache = MlaLatentCache::new(16, kv_r, rope, true)?;
    let hidden = det_vec(h, 0.1, 0.02);
    let out = layer.forward_decode_step(&dev, &hidden, &mut cache, None)?;
    assert_eq!(out.len(), h);
    assert!(out.iter().all(|v| v.is_finite()));

    // Verify gemm_row helper sanity
    let mut y = vec![0.0_f32; h];
    gemm_row(&dev, h, nh * v_hd, &vec![0.1_f32; nh * v_hd], &w_o, &mut y)?;
    assert!(y.iter().all(|v| v.is_finite()));
    Ok(())
}
