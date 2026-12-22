use std::path::Path;

use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, QuantizationMode};

use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::encoder::BertEncoderModel;

use super::ModernBertEngine;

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

fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 19 + seed * 37) % 29) as f32 - 14.0) * scale)
        .collect()
}

fn write_synthetic_modernbert_dir(
    dir: &Path,
    prefix: &str,
    num_layers: usize,
    global_every: usize,
    local_attention: usize,
    with_head: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = format!(
        r#"{{
            "model_type": "modernbert",
            "architectures": ["ModernBertForSequenceClassification"],
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": {num_layers},
            "num_attention_heads": 2,
            "norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "local_attention": {local_attention},
            "global_attn_every_n_layers": {global_every},
            "local_rope_theta": 10000.0,
            "global_rope_theta": 160000.0
        }}"#
    );
    std::fs::write(dir.join("config.json"), cfg)?;

    let tok = r#"{
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": true},
            {"id": 1, "content": "[CLS]", "special": true},
            {"id": 2, "content": "[SEP]", "special": true}
        ],
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "vocab": {
                "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9
            }
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let ones_8 = vec![1.0f32; 8];
    let mut owned_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            format!("{prefix}embeddings.tok_embeddings.weight"),
            vec![16, 8],
            make_f32(16 * 8, 1, 0.05),
        ),
        (
            format!("{prefix}embeddings.norm.weight"),
            vec![8],
            ones_8.clone(),
        ),
        (format!("{prefix}final_norm.weight"), vec![8], ones_8.clone()),
    ];

    for idx in 0..num_layers {
        let lp = format!("{prefix}layers.{idx}");
        if idx > 0 {
            owned_tensors.push((format!("{lp}.attn_norm.weight"), vec![8], ones_8.clone()));
        }
        owned_tensors.push((
            format!("{lp}.attn.Wqkv.weight"),
            vec![24, 8],
            make_f32(24 * 8, 10 + idx, 0.04),
        ));
        owned_tensors.push((
            format!("{lp}.attn.Wo.weight"),
            vec![8, 8],
            make_f32(8 * 8, 20 + idx, 0.04),
        ));
        owned_tensors.push((format!("{lp}.mlp_norm.weight"), vec![8], ones_8.clone()));
        owned_tensors.push((
            format!("{lp}.mlp.Wi.weight"),
            vec![32, 8],
            make_f32(32 * 8, 30 + idx, 0.04),
        ));
        owned_tensors.push((
            format!("{lp}.mlp.Wo.weight"),
            vec![8, 16],
            make_f32(8 * 16, 40 + idx, 0.04),
        ));
    }

    if with_head {
        owned_tensors.push((
            "head.dense.weight".to_owned(),
            vec![8, 8],
            make_f32(8 * 8, 90, 0.05),
        ));
        owned_tensors.push(("head.norm.weight".to_owned(), vec![8], ones_8));
        owned_tensors.push((
            "classifier.weight".to_owned(),
            vec![2, 8],
            make_f32(2 * 8, 91, 0.05),
        ));
    }

    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = owned_tensors
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs)
}

#[test]
fn modernbert_synthetic_end_to_end_embed_and_rerank() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    write_synthetic_modernbert_dir(dir, "model.", 4, 3, 2, true)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    assert!(arch.is_modernbert);

    let model = BertEncoderModel::load(&dev, dir, arch, QuantizationMode::Float)?;
    let (emb_full, tok_cnt) = model.embed(&dev, "a b c d e", None)?;
    assert_eq!(emb_full.len(), 8);
    assert!(tok_cnt >= 5);
    let norm: f32 = emb_full.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "expected unit L2 norm, got {norm}");

    let (emb_mat, _) = model.embed(&dev, "a b c d e", Some(4))?;
    assert_eq!(emb_mat.len(), 4);
    let mat_norm: f32 = emb_mat.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((mat_norm - 1.0).abs() < 1e-5);

    let (score, pair_len) = model.rerank_score(&dev, "a b", "c d e")?;
    assert!(pair_len >= 5);
    assert!(score.is_finite() && (0.0..=1.0).contains(&score));
    Ok(())
}

#[test]
fn modernbert_local_swa_masks_distant_tokens_and_loads_unprefixed()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    write_synthetic_modernbert_dir(dir, "", 2, 3, 2, false)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let mut arch = ModelArchConfig::from_model_dir(dir)?;
    arch.is_modernbert = false;
    arch.model_type = "custom_encoder".to_owned();
    let model = BertEncoderModel::load(&dev, dir, arch, QuantizationMode::Float)?;
    let (emb, _) = model.embed(&dev, "a b c d", None)?;
    assert_eq!(emb.len(), 8);
    assert!(emb.iter().all(|v| v.is_finite()));

    let store = SafeTensorsStore::open_dir(dir)?;
    let local_arch = ModelArchConfig::from_model_dir(dir)?;
    let (mut engine, _) =
        ModernBertEngine::load(&dev, &store, &local_arch, QuantizationMode::Float)?;
    for layer in &mut engine.layers {
        layer.is_global = false;
    }
    let h_a = engine.forward_hidden(&dev, &[4, 5, 6, 7])?;
    let h_b = engine.forward_hidden(&dev, &[4, 5, 6, 9])?;
    assert!(
        h_a[..8]
            .iter()
            .zip(h_b[..8].iter())
            .all(|(x, y)| (x - y).abs() < 1e-6),
        "token 0 must not attend to token 3 outside local_attention=2 (half_win=1)"
    );
    Ok(())
}

#[test]
fn modernbert_embed_batch_matches_single_embed_cosine_over_09999()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    write_synthetic_modernbert_dir(dir, "model.", 4, 2, 2, true)?;

    let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let arch = ModelArchConfig::from_model_dir(dir)?;
    let model = BertEncoderModel::load(&dev, dir, arch, QuantizationMode::Auto)?;

    let texts = vec![
        "a b".to_owned(),
        "a b c d e".to_owned(),
        "c d".to_owned(),
        "b c d e f".to_owned(),
    ];
    let batched = model.embed_batch(&dev, &texts, None)?;
    assert_eq!(batched.len(), texts.len());

    for (text, (b_vec, b_toks)) in texts.iter().zip(batched.iter()) {
        let (s_vec, s_toks) = model.embed(&dev, text, None)?;
        assert_eq!(*b_toks, s_toks);
        let dot: f32 = b_vec.iter().zip(s_vec.iter()).map(|(x, y)| x * y).sum();
        assert!(
            dot > 0.9999,
            "expected cosine similarity > 0.9999 for '{text}', got {dot}"
        );
    }
    Ok(())
}

#[test]
fn modernbert_gpu_encoder_graph_matches_cpu_reference_swa_gqa_rope_geglu()
-> Result<(), Box<dyn std::error::Error>> {
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    if !auto_dev.supports_encoder_graph() {
        return Ok(());
    }
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;

    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let cfg = r#"{
        "model_type": "modernbert",
        "architectures": ["ModernBertForSequenceClassification"],
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "norm_eps": 1e-5,
        "max_position_embeddings": 128,
        "local_attention": 8,
        "global_attn_every_n_layers": 2,
        "local_rope_theta": 10000.0,
        "global_rope_theta": 160000.0
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;

    let tok = r#"{
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": true},
            {"id": 1, "content": "[CLS]", "special": true},
            {"id": 2, "content": "[SEP]", "special": true}
        ],
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "vocab": {
                "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9
            }
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let h = 32usize;
    let q_dim = 32usize;
    let kv_dim = 16usize;
    let qkv_out = q_dim + 2 * kv_dim; // 64
    let inter = 48usize;
    let ones = vec![1.0f32; h];

    let mut owned_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embeddings.tok_embeddings.weight".to_owned(), vec![32, h], make_f32(32 * h, 1, 0.035)),
        ("model.embeddings.norm.weight".to_owned(), vec![h], ones.clone()),
        ("model.embeddings.norm.bias".to_owned(), vec![h], make_f32(h, 2, 0.02)),
        ("model.final_norm.weight".to_owned(), vec![h], ones.clone()),
        ("model.final_norm.bias".to_owned(), vec![h], make_f32(h, 3, 0.02)),
    ];
    for idx in 0..4 {
        let lp = format!("model.layers.{idx}");
        if idx > 0 {
            owned_tensors.push((format!("{lp}.attn_norm.weight"), vec![h], ones.clone()));
            owned_tensors.push((format!("{lp}.attn_norm.bias"), vec![h], make_f32(h, 10 + idx, 0.02)));
        }
        owned_tensors.push((format!("{lp}.attn.Wqkv.weight"), vec![qkv_out, h], make_f32(qkv_out * h, 20 + idx, 0.03)));
        owned_tensors.push((format!("{lp}.attn.Wqkv.bias"), vec![qkv_out], make_f32(qkv_out, 25 + idx, 0.02)));
        owned_tensors.push((format!("{lp}.attn.Wo.weight"), vec![h, q_dim], make_f32(h * q_dim, 30 + idx, 0.03)));
        owned_tensors.push((format!("{lp}.attn.Wo.bias"), vec![h], make_f32(h, 35 + idx, 0.02)));
        owned_tensors.push((format!("{lp}.mlp_norm.weight"), vec![h], ones.clone()));
        owned_tensors.push((format!("{lp}.mlp_norm.bias"), vec![h], make_f32(h, 40 + idx, 0.02)));
        owned_tensors.push((format!("{lp}.mlp.Wi.weight"), vec![inter * 2, h], make_f32(inter * 2 * h, 50 + idx, 0.03)));
        owned_tensors.push((format!("{lp}.mlp.Wi.bias"), vec![inter * 2], make_f32(inter * 2, 55 + idx, 0.02)));
        owned_tensors.push((format!("{lp}.mlp.Wo.weight"), vec![h, inter], make_f32(h * inter, 60 + idx, 0.03)));
        owned_tensors.push((format!("{lp}.mlp.Wo.bias"), vec![h], make_f32(h, 65 + idx, 0.02)));
    }
    owned_tensors.push(("head.dense.weight".to_owned(), vec![h, h], make_f32(h * h, 90, 0.04)));
    owned_tensors.push(("head.norm.weight".to_owned(), vec![h], ones));
    owned_tensors.push(("classifier.weight".to_owned(), vec![2, h], make_f32(2 * h, 91, 0.04)));
    owned_tensors.push(("classifier.bias".to_owned(), vec![2], make_f32(2, 92, 0.02)));

    let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = owned_tensors
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs)?;

    let arch = ModelArchConfig::from_model_dir(dir)?;
    let cpu_model = BertEncoderModel::load_cpu_reference(&cpu_dev, dir, arch.clone(), QuantizationMode::Float)?;
    let gpu_model = BertEncoderModel::load(&auto_dev, dir, arch, QuantizationMode::Auto)?;

    let mut texts = vec![
        "a".to_owned(),
        ["a"; 15].join(" "),
        ["b"; 62].join(" "),
        String::new(),
    ];
    texts.push("c d e f".to_owned());

    let cpu_embs = cpu_model.embed_batch(&cpu_dev, &texts, None)?;
    let gpu_embs = gpu_model.embed_batch(&auto_dev, &texts, None)?;
    assert_eq!(cpu_embs.len(), gpu_embs.len());
    for (idx, ((cv, clen), (gv, glen))) in cpu_embs.iter().zip(gpu_embs.iter()).enumerate() {
        assert_eq!(clen, glen);
        let cos: f32 = cv.iter().zip(gv.iter()).map(|(x, y)| x * y).sum();
        let max_diff = cv
            .iter()
            .zip(gv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        eprintln!("ModernBERT seq[{idx}] len={clen}: cos={cos:.7}, max_abs_diff={max_diff:.7}");
        assert!(cos >= 0.9995, "ModernBERT seq {idx} cos={cos} < 0.9995");
        assert!(max_diff < 1e-2, "ModernBERT seq {idx} max_diff={max_diff} >= 1e-2");
    }

    let cpu_mat = cpu_model.embed_batch(&cpu_dev, &texts, Some(16))?;
    let gpu_mat = gpu_model.embed_batch(&auto_dev, &texts, Some(16))?;
    for (idx, ((cv, _), (gv, _))) in cpu_mat.iter().zip(gpu_mat.iter()).enumerate() {
        assert_eq!(gv.len(), 16);
        let cos: f32 = cv.iter().zip(gv.iter()).map(|(x, y)| x * y).sum();
        assert!(cos >= 0.9995, "ModernBERT matryoshka seq {idx} cos={cos} < 0.9995");
    }

    let docs = vec![
        "b c d".to_owned(),
        ["a b c d"; 10].join(" "),
        "e f".to_owned(),
        "d".to_owned(),
    ];
    let (gpu_scores, gpu_toks) = gpu_model.rerank_batch(&auto_dev, "a b", &docs)?;
    let mut cpu_toks = 0usize;
    for (idx, doc) in docs.iter().enumerate() {
        let (cs, ct) = cpu_model.rerank_score(&cpu_dev, "a b", doc)?;
        cpu_toks += ct;
        let diff = (gpu_scores[idx] - cs).abs();
        eprintln!("ModernBERT rerank[{idx}]: cpu={cs:.6}, gpu={:.6}, diff={diff:.7}", gpu_scores[idx]);
        assert!(diff < 1e-2, "ModernBERT rerank[{idx}] diff={diff} >= 1e-2");
    }
    assert_eq!(gpu_toks, cpu_toks);
    Ok(())
}
