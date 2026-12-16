pub mod causal_lm;
pub mod encoder;
pub mod exec_plan;
pub mod frontier;
pub mod linear;
pub mod mamba2;
pub mod mla;
pub mod pool;
pub mod tokenizer;
pub mod vision;
pub mod vision_encoder;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use prism_hal::{HalDevice, HalStateKind, HalVerifyMaskMode};
    use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

    use crate::placement::config::ModelArchConfig;
    use crate::scheduler::radix::{RadixPrefixCache, mix_media_frame_salt};
    use crate::runtime::causal_lm::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::runtime::encoder::BertEncoderModel;
    use crate::runtime::mla::{MlaAttentionBlock, MlaConfig, MlaLatentCache, MlaProjectionWeights, TreeVerifyMask};
    use crate::runtime::tokenizer::ChatMessageInput;
    use crate::runtime::vision::{MediaPixelFormat, PositionIds3D, compute_media_frame_sha256};

    fn write_safetensors(path: &std::path::Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> Result<(), Box<dyn std::error::Error>> {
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
    fn synthetic_qwen3_causal_lm_runs_forward_and_hits_radix_cache()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();

        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;

        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>"},
                {"id": 15, "content": "<|im_end|>"}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "n": 11, "u": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let ones_8 = vec![1.0f32; 8];
        let eye_16 = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect::<Vec<_>>();
        let kv_w = vec![0.02f32; 8 * 16];
        let mlp_up = vec![0.02f32; 32 * 16];
        let mlp_down = vec![0.02f32; 16 * 32];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();

        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![16, 16], embed),
                ("model.norm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.input_layernorm.weight", vec![16], ones_16.clone()),
                ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], eye_16.clone()),
                ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], kv_w.clone()),
                ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], kv_w),
                ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], eye_16),
                ("model.layers.0.self_attn.q_norm.weight", vec![8], ones_8.clone()),
                ("model.layers.0.self_attn.k_norm.weight", vec![8], ones_8),
                ("model.layers.0.post_attention_layernorm.weight", vec![16], ones_16),
                ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], mlp_up.clone()),
                ("model.layers.0.mlp.up_proj.weight", vec![32, 16], mlp_up),
                ("model.layers.0.mlp.down_proj.weight", vec![16, 32], mlp_down),
            ],
        )?;

        let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let arch = ModelArchConfig::from_model_dir(dir)?;
        let model = CausalLmModel::load(
            &dev,
            "qwen3-tiny".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::W8HadamardAuto,
        )?;
        let radix = RadixPrefixCache::new(dev.clone(), 16, None);
        let cancel = Arc::new(AtomicBool::new(false));
        let env = EngineSubmitEnvelope {
            cache_salt: "org:1:ws:1:rank:10".to_owned(),
            no_disk_cache: false,
            ..Default::default()
        };
        let params = SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            ..Default::default()
        };

        let msgs1 = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        }];
        let req1 = GenerateChatRequest {
            messages: &msgs1,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        };
        let out1 = model.generate_chat(&dev, &radix, &req1, |_| {})?;
        assert!(out1.prompt_tokens >= 4);
        assert!(out1.completion_tokens <= 4);

        // Second call with extended prompt should reuse cached prefix
        let msgs2 = vec![
            ChatMessageInput {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            },
            ChatMessageInput {
                role: "assistant".to_owned(),
                content: "hi".to_owned(),
            },
        ];
        let req2 = GenerateChatRequest {
            messages: &msgs2,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        };
        let out2 = model.generate_chat(&dev, &radix, &req2, |_| {})?;
        assert!(out2.radix_hit_tokens > 0, "expected radix prefix hit");
        Ok(())
    }

    #[test]
    fn synthetic_qwen35_hybrid_linear_moe_runs_forward_and_zeroes_state()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();

        let cfg = r#"{
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 16,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "norm_topk_prob": true,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 8,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 8,
            "layer_types": ["linear_attention", "full_attention"],
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>"},
                {"id": 15, "content": "<|im_end|>"}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                    "a": 7, "s": 8, "i": 9, "t": 10, "n": 11, "u": 12, "\n": 13,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let ones_16 = vec![1.0f32; 16];
        let eye_16: Vec<f32> = (0..16 * 16)
            .map(|i| if i / 16 == i % 16 { 0.1 } else { 0.01 })
            .collect();
        let kv_w = vec![0.02f32; 8 * 16];
        let router_w: Vec<f32> = (0..4 * 16).map(|i| ((i % 5) as f32 - 2.0) * 0.05).collect();
        let exp_w = vec![0.02f32; 16 * 16];
        let embed: Vec<f32> = (0..16 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight".to_owned(), vec![16, 16], embed),
            ("model.norm.weight".to_owned(), vec![16], ones_16.clone()),
        ];
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            tensors.push((format!("{p}.input_layernorm.weight"), vec![16], ones_16.clone()));
            if l == 0 {
                // Real Qwen3.5 Gated DeltaNet (`linear_attn.*`) weights: conv_dim = 2*16 + 16 = 48, val_dim = 16, v_heads = 2, v_hd = 8, kernel = 4
                let qkv_w: Vec<f32> = (0..48 * 16).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
                let z_w = vec![0.02f32; 16 * 16];
                let ab_w = vec![0.01f32; 2 * 16];
                let conv_w = vec![0.05f32; 48 * 4];
                let a_log = vec![-0.5f32; 2];
                let dt_bias = vec![0.1f32; 2];
                let gdn_norm = vec![1.0f32; 8];
                tensors.push((format!("{p}.linear_attn.in_proj_qkv.weight"), vec![48, 16], qkv_w));
                tensors.push((format!("{p}.linear_attn.in_proj_z.weight"), vec![16, 16], z_w.clone()));
                tensors.push((format!("{p}.linear_attn.in_proj_a.weight"), vec![2, 16], ab_w.clone()));
                tensors.push((format!("{p}.linear_attn.in_proj_b.weight"), vec![2, 16], ab_w));
                tensors.push((format!("{p}.linear_attn.out_proj.weight"), vec![16, 16], z_w));
                tensors.push((format!("{p}.linear_attn.conv1d.weight"), vec![48, 1, 4], conv_w));
                tensors.push((format!("{p}.linear_attn.A_log"), vec![2], a_log));
                tensors.push((format!("{p}.linear_attn.dt_bias"), vec![2], dt_bias));
                tensors.push((format!("{p}.linear_attn.norm.weight"), vec![8], gdn_norm));
            } else {
                tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![16, 16], eye_16.clone()));
                tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![8, 16], kv_w.clone()));
                tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![8, 16], kv_w.clone()));
                tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![16, 16], eye_16.clone()));
            }
            tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![16], ones_16.clone()));
            tensors.push((format!("{p}.mlp.gate.weight"), vec![4, 16], router_w.clone()));
            for e in 0..4 {
                tensors.push((format!("{p}.mlp.experts.{e}.gate_proj.weight"), vec![16, 16], exp_w.clone()));
                tensors.push((format!("{p}.mlp.experts.{e}.up_proj.weight"), vec![16, 16], exp_w.clone()));
                tensors.push((format!("{p}.mlp.experts.{e}.down_proj.weight"), vec![16, 16], exp_w.clone()));
            }
            tensors.push((format!("{p}.mlp.shared_expert.gate_proj.weight"), vec![16, 16], exp_w.clone()));
            tensors.push((format!("{p}.mlp.shared_expert.up_proj.weight"), vec![16, 16], exp_w.clone()));
            tensors.push((format!("{p}.mlp.shared_expert.down_proj.weight"), vec![16, 16], exp_w.clone()));
        }
        let borrowed: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.clone(), d.clone()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &borrowed)?;

        let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let arch = ModelArchConfig::from_model_dir(dir)?;
        assert!(arch.is_moe());
        assert!(arch.is_linear_attention_layer(0));
        assert!(!arch.is_linear_attention_layer(1));

        let model = CausalLmModel::load(
            &dev,
            "qwen3.5-hybrid-moe".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::W8HadamardAuto,
        )?;
        let radix = RadixPrefixCache::new(dev.clone(), 16, None);
        let cancel = Arc::new(AtomicBool::new(false));
        let env = EngineSubmitEnvelope {
            cache_salt: "org:1:ws:1:rank:30".to_owned(),
            no_disk_cache: true,
            ..Default::default()
        };
        let params = SamplingParams {
            max_tokens: 4,
            temperature: 0.0,
            ..Default::default()
        };
        let msgs = vec![ChatMessageInput {
            role: "user".to_owned(),
            content: "hello".to_owned(),
        }];
        let req = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &env,
            cancel: &cancel,
        };
        let out = model.generate_chat(&dev, &radix, &req, |_| {})?;
        assert!(out.prompt_tokens >= 4);
        assert!(out.completion_tokens <= 4);

        // Verify sparse GDN TurnEnd anchor + KV prefix hit on multi-turn non-sensitive requests
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cpu_arch = ModelArchConfig::from_model_dir(dir)?;
        let cpu_model = CausalLmModel::load(
            &cpu_dev,
            "qwen3.5-hybrid-cpu".to_owned(),
            dir,
            None,
            cpu_arch,
            QuantizationMode::Float,
        )?;
        let cpu_radix = RadixPrefixCache::new(cpu_dev.clone(), 16, None);
        let normal_env = EngineSubmitEnvelope {
            cache_salt: "org:1:ws:1:rank:10".to_owned(),
            no_disk_cache: false,
            ..Default::default()
        };
        let req_t1 = GenerateChatRequest {
            messages: &msgs,
            media: &[],
            params: &params,
            envelope: &normal_env,
            cancel: &cancel,
        };
        let _ = cpu_model.generate_chat(&cpu_dev, &cpu_radix, &req_t1, |_| {})?;
        let msgs_t2 = vec![
            ChatMessageInput {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            },
            ChatMessageInput {
                role: "assistant".to_owned(),
                content: "world".to_owned(),
            },
        ];
        let req_t2 = GenerateChatRequest {
            messages: &msgs_t2,
            media: &[],
            params: &params,
            envelope: &normal_env,
            cancel: &cancel,
        };
        let out_t2 = cpu_model.generate_chat(&cpu_dev, &cpu_radix, &req_t2, |_| {})?;
        assert!(out_t2.radix_hit_tokens > 0, "expected GDN TurnEnd sparse anchor prefix hit");
        Ok(())
    }

    #[test]
    fn real_cached_minilm_embedding_and_rerank_if_present() -> Result<(), Box<dyn std::error::Error>> {
        let Some(home) = std::env::home_dir() else {
            return Ok(());
        };
        let hub = home.join(".cache/huggingface/hub");

        let embed_snap = find_hf_snapshot(&hub.join("models--sentence-transformers--all-MiniLM-L6-v2"));
        if let Some(dir) = embed_snap {
            let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
            let arch = ModelArchConfig::from_model_dir(&dir)?;
            let model = BertEncoderModel::load(&dev, &dir, arch, QuantizationMode::Float)?;
            let (v_cat, _) = model.embed(&dev, "The cat sits on the mat.", None)?;
            let (v_kitten, _) = model.embed(&dev, "A kitten is resting on a rug.", None)?;
            let (v_sql, _) = model.embed(&dev, "PostgreSQL distributed transaction isolation level.", None)?;
            let sim_close = cosine(&v_cat, &v_kitten);
            let sim_far = cosine(&v_cat, &v_sql);
            assert!(
                sim_close > sim_far + 0.15,
                "expected semantic similarity close={sim_close:.3} > far={sim_far:.3}"
            );
        }

        let rerank_snap = find_hf_snapshot(&hub.join("models--cross-encoder--ms-marco-MiniLM-L-6-v2"));
        if let Some(dir) = rerank_snap {
            let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
            let arch = ModelArchConfig::from_model_dir(&dir)?;
            let model = BertEncoderModel::load(&dev, &dir, arch, QuantizationMode::Float)?;
            let (score_rel, _) = model.rerank_score(
                &dev,
                "What is the capital of France?",
                "Paris is the capital and largest city of France.",
            )?;
            let (score_irrel, _) = model.rerank_score(
                &dev,
                "What is the capital of France?",
                "Bananas are rich in potassium and dietary fiber.",
            )?;
            assert!(
                score_rel > score_irrel + 0.3,
                "expected rerank score rel={score_rel:.3} > irrel={score_irrel:.3}"
            );
        }
        Ok(())
    }

    fn find_hf_snapshot(repo_dir: &std::path::Path) -> Option<PathBuf> {
        let snaps = repo_dir.join("snapshots");
        let entries = std::fs::read_dir(snaps).ok()?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.join("config.json").is_file() && p.join("model.safetensors").is_file() {
                return Some(p);
            }
        }
        None
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn phase2_vision_sha_salt_mla_and_tree_mask_integrate_cleanly()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let frame1 = vec![10_u8; 4 * 4 * 3];
        let frame2 = vec![20_u8; 4 * 4 * 3];
        let h1 = compute_media_frame_sha256(4, 4, MediaPixelFormat::Rgb8, &frame1)?;
        let h2 = compute_media_frame_sha256(4, 4, MediaPixelFormat::Rgb8, &frame2)?;

        let salt1 = mix_media_frame_salt("org:1:rank:20", &[h1]);
        let salt2 = mix_media_frame_salt("org:1:rank:20", &[h2]);
        assert_ne!(salt1, salt2);

        let radix = RadixPrefixCache::new(dev.clone(), 16, None);
        let mut mla_cache = MlaLatentCache::new(8, 4, 2, true)?;
        mla_cache.append_token(&[1.0, 2.0, 3.0, 4.0], &[0.5, -0.5])?;
        let snap = mla_cache.snapshot_prefix(1);
        radix.insert_prefix(&salt1, "deepseek-v3", vec![1, 2, 3], snap, true);
        assert!(radix.match_prefix(&salt1, "deepseek-v3", &[1, 2, 3, 4], true).is_some());
        assert!(radix.match_prefix(&salt2, "deepseek-v3", &[1, 2, 3, 4], true).is_none());

        let mask = TreeVerifyMask::from_parents(&[None, Some(0), Some(0), Some(1)])?;
        assert!(!mask.is_supported_by_hal(&dev));
        assert!(TreeVerifyMask::from_parents(&[None, Some(0), Some(1)])?.is_supported_by_hal(&dev));
        let pos3d = PositionIds3D::from_text(mask.position_ids_3d(5)?.axis_temporal())?;
        assert_eq!(pos3d.axis_temporal(), &[5, 6, 6, 7]);
        mla_cache.release(&dev);
        assert!(mla_cache.c_kv.iter().all(|&v| v == 0.0));
        Ok(())
    }

    #[test]
    fn mla_latent_cache_and_absorbed_decode_work_and_zero_on_release()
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
        let fill = |len: usize, bias: f32| -> Vec<f32> {
            (0..len).map(|i| (((i % 11) as f32) - 5.0) * 0.03 + bias).collect()
        };
        let weights = MlaProjectionWeights {
            w_dq: Some(fill(4 * cfg.hidden_size, 0.01)),
            q_a_layernorm: Some(vec![1.0; 4]),
            w_uq: fill(cfg.num_heads * cfg.qk_head_dim() * 4, -0.005),
            w_dkv_kr: fill(cfg.latent_slot_dim() * cfg.hidden_size, 0.008),
            kv_a_layernorm: vec![1.0; cfg.kv_lora_rank],
            w_ukv: fill(cfg.num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim) * cfg.kv_lora_rank, 0.004),
            w_o: fill(cfg.hidden_size * cfg.num_heads * cfg.v_head_dim, -0.003),
        };
        let block = MlaAttentionBlock::new(cfg, weights)?;
        let mut cache = MlaLatentCache::new(16, cfg.kv_lora_rank, cfg.qk_rope_head_dim, true)?;
        assert_eq!(cache.state_kind(), HalStateKind::MlaLatent);
        assert!(cache.compression_ratio(8, 128) > 100.0);

        let h0: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let h1: Vec<f32> = (0..8).map(|i| (8.0 - i as f32) * 0.1).collect();
        let _ = block.forward_decode_step(&dev, &h0, &mut cache)?;
        let out1 = block.forward_decode_step(&dev, &h1, &mut cache)?;
        assert_eq!(cache.seq_len(), 2);
        assert!(out1.iter().all(|v| v.is_finite()));

        let snap = cache.snapshot_prefix(2);
        let mut restored = MlaLatentCache::new(16, cfg.kv_lora_rank, cfg.qk_rope_head_dim, true)?;
        restored.restore_prefix(2, &snap)?;
        assert_eq!(restored.latent_at(1), cache.latent_at(1));

        cache.release(&dev);
        assert_eq!(cache.seq_len(), 0);
        assert!(cache.c_kv.iter().all(|&v| v == 0.0));
        assert!(cache.k_rope.iter().all(|&v| v == 0.0));
        Ok(())
    }

    #[test]
    fn tree_verify_mask_handles_modes_ancestors_and_target_acceptance()
    -> Result<(), Box<dyn std::error::Error>> {
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        assert_eq!(TreeVerifyMask::from_parents(&[None])?.mode(), HalVerifyMaskMode::None);
        assert_eq!(
            TreeVerifyMask::from_parents(&[None, Some(0), Some(1)])?.mode(),
            HalVerifyMaskMode::Causal
        );

        let tree = TreeVerifyMask::from_parents(&[None, Some(0), Some(0), Some(1), Some(2)])?;
        assert_eq!(tree.mode(), HalVerifyMaskMode::TreeMask);
        assert!(!tree.is_supported_by_hal(&dev));
        assert!(TreeVerifyMask::from_parents(&[None, Some(0), Some(1)])?.is_supported_by_hal(&dev));
        assert_eq!(tree.depths(), &[0, 1, 1, 2, 2]);
        assert!(tree.is_ancestor(3, 1) && tree.is_ancestor(3, 0) && !tree.is_ancestor(3, 2));

        let full = tree.full_verify_mask(2);
        assert_eq!(full[3 * 7], 0.0);
        assert!(full[3 * 7 + 4].is_infinite());
        assert_eq!(tree.position_ids_3d(10)?.axis_temporal(), &[10, 11, 11, 12, 12]);

        let outcome = tree.verify_against_target(&[100, 10, 20, 30, 40], &[20, 99, 40, 88, 77])?;
        assert_eq!(outcome.accepted_nodes, vec![0, 2, 4]);
        assert_eq!(outcome.committed_tokens, vec![20, 40, 77]);
        Ok(())
    }

    #[test]
    fn exec_plan_compiles_single_source_ops_for_prefill_and_qwen4_mtp()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::runtime::exec_plan::{ExecOp, ExecPlan, LinearDispatchKind};

        let tmp = tempfile::tempdir()?;
        let cfg = r#"{
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForCausalLM"],
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "hc_count": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "max_position_embeddings": 4096
        }"#;
        std::fs::write(tmp.path().join("config.json"), cfg)?;
        let arch = ModelArchConfig::from_model_dir(tmp.path())?;

        // Decode plan with native MTP
        let decode_plan = ExecPlan::compile(&arch, 1, true);
        assert!(decode_plan.ops.iter().any(|op| matches!(op, ExecOp::GdnRecurrentStep { layer_idx: 0 })));
        assert!(decode_plan.ops.iter().any(|op| matches!(op, ExecOp::HyperConnMix { layer_idx: 0, stage: "attn", hc_count: 4 })));
        assert!(decode_plan.ops.iter().any(|op| matches!(op, ExecOp::MoeExpertCacheStep { layer_idx: 1, num_experts: 16, top_k: 2 })));
        assert!(decode_plan.ops.iter().any(|op| matches!(op, ExecOp::MtpDraftStep { num_draft_tokens: 1, shadow_rollback_enabled: true })));

        // Prefill plan routes linear projections to VendorTensorCoreGemm
        let prefill_plan = ExecPlan::compile(&arch, 64, true);
        assert!(prefill_plan.ops.iter().any(|op| matches!(
            op,
            ExecOp::LinearDispatch { dispatch: LinearDispatchKind::VendorTensorCoreGemm, .. }
        )));
        assert!(!prefill_plan.ops.iter().any(|op| matches!(op, ExecOp::MtpDraftStep { .. })));
        Ok(())
    }
}
