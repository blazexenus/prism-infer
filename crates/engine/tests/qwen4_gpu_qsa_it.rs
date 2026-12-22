//! Wave A4 P2 #3 real-device Metal E2E acceptance tests for:
//! 1. All-variant Qwen4 GPU admission (dense / `hc_count <= 1` and full `HC + GDN + PLE + QSA`);
//! 2. QSA sparse attention offload (short-context passthrough + long-context block/token top-k);
//! 3. Qwen4 `batch_size > 1` batched prefill parity (including GDN WY chunk & PLE conv ring);
//! 4. Speculative verification (`verify_tokens` / Predicted Outputs) & unified `ShadowSlot` atomic
//!    rollback across QSA + PLE + GDN;
//! 5. Lifting `256` MoE expert hard cap (`moe_num_experts = 384 > 256`) on single & batched paths.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use prism_engine::placement::config::ModelArchConfig;
use prism_engine::runtime::causal_lm::{
    CausalLmModel, GenerateChatRequest, SamplingParams, SpecDraftSource, SpecOffloadConfig,
};
use prism_engine::runtime::tokenizer::ChatMessageInput;
use prism_engine::scheduler::radix::RadixPrefixCache;
use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, EngineSubmitEnvelope, QuantizationMode};

enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
    F8E4M3(Vec<u8>),
}

impl TensorData {
    fn dtype_tag(&self) -> &'static str {
        match self {
            Self::F32(_) => "F32",
            Self::I64(_) => "I64",
            Self::F8E4M3(_) => "F8_E4M3",
        }
    }

    fn append_le_bytes(&self, dst: &mut Vec<u8>) {
        match self {
            Self::F32(vals) => {
                for &v in vals {
                    dst.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::I64(vals) => {
                for &v in vals {
                    dst.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::F8E4M3(vals) => {
                dst.extend_from_slice(vals);
            }
        }
    }
}

fn write_safetensors_typed(
    path: &Path,
    tensors: &[(String, Vec<usize>, TensorData)],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, data) in tensors {
        let start = payload.len() as u64;
        data.append_le_bytes(&mut payload);
        let end = payload.len() as u64;
        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".to_owned(),
            serde_json::Value::String(data.dtype_tag().to_owned()),
        );
        entry.insert(
            "shape".to_owned(),
            serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
        );
        entry.insert(
            "data_offsets".to_owned(),
            serde_json::Value::Array(vec![start.into(), end.into()]),
        );
        header.insert(name.clone(), serde_json::Value::Object(entry));
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes)?;
    Ok(())
}

fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 19 + seed * 37 + 5) % 29) as f32 - 14.0) * scale)
        .collect()
}

fn write_test_tokenizer(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let tok = r#"{
        "added_tokens": [
            {"id": 14, "content": "<|im_start|>", "special": true},
            {"id": 15, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "w": 4, "r": 5, "d": 6,
                "a": 7, "s": 8, "i": 9, "t": 10, "n": 11, " ": 12, "\n": 13,
                "<|im_start|>": 14, "<|im_end|>": 15
            },
            "merges": []
        }
    }"#;
    std::fs::write(dir.join("tokenizer.json"), tok)?;
    Ok(())
}

fn push_f32(
    tensors: &mut Vec<(String, Vec<usize>, TensorData)>,
    name: impl Into<String>,
    shape: Vec<usize>,
    data: Vec<f32>,
) {
    tensors.push((name.into(), shape, TensorData::F32(data)));
}

fn push_i64(
    tensors: &mut Vec<(String, Vec<usize>, TensorData)>,
    name: impl Into<String>,
    shape: Vec<usize>,
    data: Vec<i64>,
) {
    tensors.push((name.into(), shape, TensorData::I64(data)));
}

/// Encodes a 2D weight tensor as native `F8_E4M3` + `weight_scale_inv` (`group_size = 64`),
/// exercising `LinearStorage::Fp8` loading even under `QuantizationMode::Float`.
fn push_fp8_linear(
    tensors: &mut Vec<(String, Vec<usize>, TensorData)>,
    weight_name: impl Into<String>,
    out_dim: usize,
    in_dim: usize,
    seed: usize,
    scale: f32,
) {
    // Valid FP8 E4M3 codes spanning [-4.0, +4.0] without NaN/Inf.
    const FP8_CODES: [u8; 16] = [
        0x30, 0x34, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x28,
        0xb0, 0xb4, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8, 0xa8,
    ];
    let wname = weight_name.into();
    let sname = format!("{wname}_scale_inv");
    let groups = in_dim.div_ceil(64);
    let bytes: Vec<u8> = (0..out_dim * in_dim)
        .map(|i| FP8_CODES[(i * 13 + seed * 29 + 5) % FP8_CODES.len()])
        .collect();
    let scales: Vec<f32> = (0..out_dim * groups)
        .map(|i| scale * (0.75 + ((i + seed) % 5) as f32 * 0.125))
        .collect();
    tensors.push((wname, vec![out_dim, in_dim], TensorData::F8E4M3(bytes)));
    tensors.push((sname, vec![out_dim, groups], TensorData::F32(scales)));
}

#[derive(Clone, Copy)]
struct QsaTensorVariant {
    with_weights_proj: bool,
    with_k_norm_bias: bool,
}

impl Default for QsaTensorVariant {
    fn default() -> Self {
        Self {
            with_weights_proj: true,
            with_k_norm_bias: true,
        }
    }
}

struct QsaTensorSpec {
    hidden_size: usize,
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    seed_base: usize,
    variant: QsaTensorVariant,
}

fn append_qsa_tensors(
    tensors: &mut Vec<(String, Vec<usize>, TensorData)>,
    layer_prefix: &str,
    spec: QsaTensorSpec,
) {
    let QsaTensorSpec {
        hidden_size,
        n_heads,
        kv_heads,
        head_dim,
        seed_base,
        variant,
    } = spec;
    let q_out = n_heads * head_dim;
    let k_out = kv_heads * head_dim;
    let p = format!("{layer_prefix}.self_attn.indexer");
    push_f32(
        tensors,
        format!("{p}.q_proj.weight"),
        vec![q_out, hidden_size],
        make_f32(q_out * hidden_size, seed_base, 0.04),
    );
    push_f32(
        tensors,
        format!("{p}.k_proj.weight"),
        vec![k_out, hidden_size],
        make_f32(k_out * hidden_size, seed_base + 1, 0.04),
    );
    if variant.with_weights_proj {
        push_f32(
            tensors,
            format!("{p}.weights_proj.weight"),
            vec![n_heads, hidden_size],
            make_f32(n_heads * hidden_size, seed_base + 2, 0.03),
        );
    }
    push_f32(
        tensors,
        format!("{p}.q_norm.weight"),
        vec![head_dim],
        vec![0.15; head_dim],
    );
    if variant.with_k_norm_bias {
        push_f32(
            tensors,
            format!("{p}.k_norm.weight"),
            vec![k_out],
            vec![0.85; k_out],
        );
        push_f32(
            tensors,
            format!("{p}.k_norm.bias"),
            vec![k_out],
            make_f32(k_out, seed_base + 3, 0.02),
        );
    } else {
        // unit_offset_rmsnorm=true applies (1 + w) on RMSNorm weights when bias is absent.
        push_f32(
            tensors,
            format!("{p}.k_norm.weight"),
            vec![k_out],
            vec![-0.1; k_out],
        );
    }
}

#[derive(Clone, Copy)]
struct Qwen4FixtureOpts {
    hc_count: usize,
    hc_lowrank: usize,
    include_gdn: bool,
    include_ple: bool,
    include_qsa: bool,
    qsa_variant: QsaTensorVariant,
    num_experts: usize,
    top_k: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
}

fn build_qwen4_fixture(dir: &Path, opts: Qwen4FixtureOpts) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    write_test_tokenizer(dir)?;
    let vocab = 16usize;
    let h = 64usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 16usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let inter = 64usize;
    let is_hc = opts.hc_count > 1;
    let num_layers = if opts.include_gdn || opts.include_ple { 2usize } else { 1usize };
    let layer_types_json = if opts.include_gdn {
        r#""layer_types": ["linear_attention", "full_attention"],"#
    } else if num_layers == 2 {
        r#""layer_types": ["full_attention", "full_attention"],"#
    } else {
        r#""layer_types": ["full_attention"],"#
    };
    let moe_json = if opts.num_experts > 0 {
        format!(
            r#"
            "num_experts": {},
            "num_experts_per_tok": {},
            "moe_intermediate_size": {},
            "shared_expert_intermediate_size": {},"#,
            opts.num_experts, opts.top_k, inter, inter
        )
    } else {
        String::new()
    };
    let ple_json = if opts.include_ple {
        r#"
        "ple_layer_ids": [2],
        "ple_embed_dim": 64,
        "ple_conv_kernel_size": 2,
        "ngram_size": 3,
        "heads_per_ngram": 4,"#
    } else {
        r#"
        "ple_layer_ids": [],"#
    };
    let qsa_json = if opts.include_qsa {
        format!(
            r#"
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": {},
            "indexer_compress_ratio": {},"#,
            opts.indexer_budget, opts.indexer_compress_ratio
        )
    } else {
        String::new()
    };
    let gdn_json = if opts.include_gdn {
        r#"
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 1,
        "linear_value_head_dim": 128,"#
    } else {
        ""
    };
    let model_type = if opts.num_experts > 0 { "qwen4_moe" } else { "qwen4" };
    let cfg = format!(
        r#"{{
            "model_type": "{model_type}",
            "architectures": ["Qwen4ForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_hidden_layers": {num_layers},
            "num_attention_heads": {num_heads},
            "num_key_value_heads": {num_kv_heads},
            "head_dim": {head_dim},
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "eos_token_id": 15,
            "hidden_act": "silu",
            "attn_output_gate": true,
            "hc_count": {},
            "hc_lowrank": {},
            {layer_types_json}
            {moe_json}
            {ple_json}
            {qsa_json}
            {gdn_json}
            "rope_theta": 100000.0
        }}"#,
        opts.hc_count, opts.hc_lowrank
    );
    std::fs::write(dir.join("config.json"), cfg)?;

    let mut embed = make_f32(vocab * h, 1, 0.045);
    // Dampen special tokens (<|im_start|>=14, <|im_end|>=15) so synthetic tests never stop on token 1.
    embed[14 * h..16 * h].iter_mut().for_each(|v| *v *= 0.02);

    let mut tensors = Vec::new();
    push_f32(&mut tensors, "model.embed_tokens.weight", vec![vocab, h], embed);
    let zeros_h = vec![0.0f32; h];

    if is_hc {
        let hc_h = opts.hc_count * h;
        let lr = opts.hc_lowrank;
        push_f32(&mut tensors, "model.hyper_connection_mixer.hc_norm.weight", vec![hc_h], vec![0.0; hc_h]);
        push_f32(
            &mut tensors,
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            vec![lr, hc_h],
            make_f32(lr * hc_h, 3, 0.03),
        );
        push_f32(
            &mut tensors,
            "model.hyper_connection_mixer.input_mix_weight_up.weight",
            vec![hc_h, lr],
            make_f32(hc_h * lr, 4, 0.03),
        );
    } else {
        push_f32(&mut tensors, "model.norm.weight", vec![h], zeros_h.clone());
    }

    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        let sb = 20 + l * 30;
        if is_hc {
            let hc_h = opts.hc_count * h;
            let lr = opts.hc_lowrank;
            for kind in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let k_off = if kind.starts_with("attn") { 0 } else { 4 };
                push_f32(&mut tensors, format!("{p}.{kind}.hc_norm.weight"), vec![hc_h], vec![0.0; hc_h]);
                push_f32(
                    &mut tensors,
                    format!("{p}.{kind}.input_mix_weight_down.weight"),
                    vec![lr, hc_h],
                    make_f32(lr * hc_h, sb + k_off, 0.03),
                );
                push_f32(
                    &mut tensors,
                    format!("{p}.{kind}.input_mix_weight_up.weight"),
                    vec![hc_h, lr],
                    make_f32(hc_h * lr, sb + k_off + 1, 0.03),
                );
                push_f32(
                    &mut tensors,
                    format!("{p}.{kind}.block_inject_weight.weight"),
                    vec![opts.hc_count, hc_h],
                    make_f32(opts.hc_count * hc_h, sb + k_off + 2, 0.04),
                );
            }
        } else {
            push_f32(&mut tensors, format!("{p}.input_layernorm.weight"), vec![h], zeros_h.clone());
            push_f32(&mut tensors, format!("{p}.post_attention_layernorm.weight"), vec![h], zeros_h.clone());
        }

        if opts.include_ple && l == 1 {
            let hc_h = opts.hc_count * h;
            let pp = format!("{p}.ple");
            let ep = format!("{pp}.ple_embedding");
            push_i64(&mut tensors, format!("{ep}.layer_multipliers"), vec![3], vec![1, 5, 11]);
            push_i64(&mut tensors, format!("{ep}.ngram_heads_vocab_sizes"), vec![8], vec![16; 8]);
            push_i64(
                &mut tensors,
                format!("{ep}.ngram_heads_offsets"),
                vec![8],
                vec![0, 16, 32, 48, 64, 80, 96, 112],
            );
            push_f32(
                &mut tensors,
                format!("{ep}.ngram_embedding.weight"),
                vec![128, 8],
                make_f32(128 * 8, sb + 7, 0.04),
            );
            push_f32(
                &mut tensors,
                format!("{pp}.key_proj.weight"),
                vec![hc_h, 64],
                make_f32(hc_h * 64, sb + 8, 0.03),
            );
            push_f32(
                &mut tensors,
                format!("{pp}.value_proj.weight"),
                vec![h, 64],
                make_f32(h * 64, sb + 9, 0.03),
            );
            push_f32(&mut tensors, format!("{pp}.norm_key.weight"), vec![hc_h], vec![0.0; hc_h]);
            push_f32(&mut tensors, format!("{pp}.norm_query.weight"), vec![hc_h], vec![0.0; hc_h]);
            push_f32(&mut tensors, format!("{pp}.norm_conv.weight"), vec![hc_h], vec![0.0; hc_h]);
            push_f32(
                &mut tensors,
                format!("{pp}.conv1d.weight"),
                vec![hc_h, 1, 2],
                make_f32(hc_h * 2, sb + 10, 0.04),
            );
        }

        if opts.include_gdn && l == 0 {
            let lp = format!("{p}.linear_attn");
            push_f32(&mut tensors, format!("{lp}.in_proj_qkv.weight"), vec![384, h], make_f32(384 * h, sb + 11, 0.02));
            push_f32(&mut tensors, format!("{lp}.in_proj_z.weight"), vec![128, h], make_f32(128 * h, sb + 12, 0.02));
            push_f32(&mut tensors, format!("{lp}.in_proj_a.weight"), vec![1, h], make_f32(h, sb + 13, 0.03));
            push_f32(&mut tensors, format!("{lp}.in_proj_b.weight"), vec![1, h], make_f32(h, sb + 14, 0.03));
            push_f32(&mut tensors, format!("{lp}.out_proj.weight"), vec![h, 128], make_f32(h * 128, sb + 15, 0.02));
            push_f32(&mut tensors, format!("{lp}.conv1d.weight"), vec![384, 1, 4], make_f32(384 * 4, sb + 16, 0.04));
            push_f32(&mut tensors, format!("{lp}.A_log"), vec![1], vec![-1.2]);
            push_f32(&mut tensors, format!("{lp}.dt_bias"), vec![1], vec![0.1]);
            push_f32(&mut tensors, format!("{lp}.norm.weight"), vec![128], vec![1.0; 128]);
        } else {
            let sp = format!("{p}.self_attn");
            push_f32(&mut tensors, format!("{sp}.q_proj.weight"), vec![2 * q_dim, h], make_f32(2 * q_dim * h, sb + 11, 0.03));
            push_f32(&mut tensors, format!("{sp}.k_proj.weight"), vec![kv_dim, h], make_f32(kv_dim * h, sb + 12, 0.03));
            push_f32(&mut tensors, format!("{sp}.v_proj.weight"), vec![kv_dim, h], make_f32(kv_dim * h, sb + 13, 0.03));
            push_f32(&mut tensors, format!("{sp}.o_proj.weight"), vec![h, q_dim], make_f32(h * q_dim, sb + 14, 0.03));
            push_f32(&mut tensors, format!("{sp}.q_norm.weight"), vec![head_dim], vec![0.0; head_dim]);
            push_f32(&mut tensors, format!("{sp}.k_norm.weight"), vec![head_dim], vec![0.0; head_dim]);
            if opts.include_qsa {
                append_qsa_tensors(
                    &mut tensors,
                    &p,
                    QsaTensorSpec {
                        hidden_size: h,
                        n_heads: 2,
                        kv_heads: 1,
                        head_dim: 16,
                        seed_base: sb + 15,
                        variant: opts.qsa_variant,
                    },
                );
            }
        }

        if opts.num_experts > 0 {
            let ne = opts.num_experts;
            push_f32(&mut tensors, format!("{p}.mlp.gate.weight"), vec![ne, h], make_f32(ne * h, sb + 19, 0.04));
            push_f32(
                &mut tensors,
                format!("{p}.mlp.experts.gate_up_proj"),
                vec![ne, 2 * inter, h],
                make_f32(ne * 2 * inter * h, sb + 20, 0.02),
            );
            push_f32(
                &mut tensors,
                format!("{p}.mlp.experts.down_proj"),
                vec![ne, h, inter],
                make_f32(ne * h * inter, sb + 21, 0.02),
            );
            push_f32(&mut tensors, format!("{p}.mlp.shared_expert.gate_proj.weight"), vec![inter, h], make_f32(inter * h, sb + 22, 0.03));
            push_f32(&mut tensors, format!("{p}.mlp.shared_expert.up_proj.weight"), vec![inter, h], make_f32(inter * h, sb + 23, 0.03));
            push_f32(&mut tensors, format!("{p}.mlp.shared_expert.down_proj.weight"), vec![h, inter], make_f32(h * inter, sb + 24, 0.03));
            push_f32(&mut tensors, format!("{p}.mlp.shared_expert_gate.weight"), vec![1, h], make_f32(h, sb + 25, 0.25));
        } else {
            push_f32(&mut tensors, format!("{p}.mlp.gate_proj.weight"), vec![inter, h], make_f32(inter * h, sb + 19, 0.03));
            push_f32(&mut tensors, format!("{p}.mlp.up_proj.weight"), vec![inter, h], make_f32(inter * h, sb + 20, 0.03));
            push_f32(&mut tensors, format!("{p}.mlp.down_proj.weight"), vec![h, inter], make_f32(h * inter, sb + 21, 0.03));
        }
    }

    write_safetensors_typed(&dir.join("model.safetensors"), &tensors)
}

fn greedy_request<'a>(
    msgs: &'a [ChatMessageInput],
    params: &'a SamplingParams,
    env: &'a EngineSubmitEnvelope,
    cancel: &'a Arc<AtomicBool>,
) -> GenerateChatRequest<'a> {
    GenerateChatRequest {
        messages: msgs,
        media: &[],
        params,
        envelope: env,
        cancel,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32, Box<dyn std::error::Error>> {
    if a.len() != b.len() {
        return Err(format!("slice length mismatch: {} vs {}", a.len(), b.len()).into());
    }
    let mut best = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err("non-finite logit encountered".into());
        }
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    Ok(best)
}

fn argmax_slice(vals: &[f32]) -> Result<u32, Box<dyn std::error::Error>> {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("non-finite logit at index {i}").into());
        }
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    Ok(best_i as u32)
}

fn run_metal_vs_cpu_parity_case(
    model_dir: &Path,
    tag: &str,
    prompt_content: &str,
    max_tokens: usize,
    min_prompt_tokens: usize,
) -> Result<(CausalLmModel, CausalLmModel, Vec<u32>), Box<dyn std::error::Error>> {
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    #[cfg(target_os = "macos")]
    assert_eq!(
        auto_dev.backend(),
        AccelBackend::Metal,
        "{tag}: Auto device on macOS must resolve to Metal"
    );
    let arch = ModelArchConfig::from_model_dir(model_dir)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        format!("{tag}-cpu"),
        model_dir,
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        format!("{tag}-auto"),
        model_dir,
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    if auto_dev.backend() == AccelBackend::Metal {
        assert_eq!(
            auto_model.active_execution_backend(),
            AccelBackend::Metal,
            "{tag}: expected active_execution_backend == Metal"
        );
        assert!(
            auto_model.metal_graph().is_some(),
            "{tag}: expected MetalCausalGraph resident on Metal backend"
        );
    }
    let cpu_radix = RadixPrefixCache::new(cpu_dev, 16, None);
    let auto_radix = RadixPrefixCache::new(auto_dev, 16, None);
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: prompt_content.to_owned(),
    }];
    let params = SamplingParams {
        max_tokens,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let req = greedy_request(&msgs, &params, &env, &cancel);
    let cpu_out = cpu_model.generate_chat_speculative(
        &cpu_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let auto_out = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    assert!(
        auto_out.output.prompt_tokens >= min_prompt_tokens,
        "{tag}: prompt_tokens {} < required min_prompt_tokens {min_prompt_tokens}",
        auto_out.output.prompt_tokens
    );
    assert_eq!(
        auto_out.generated_ids.len(),
        max_tokens,
        "{tag}: expected full {max_tokens} tokens generated without early EOS"
    );
    assert_eq!(
        auto_out.generated_ids, cpu_out.generated_ids,
        "{tag}: GPU Greedy token sequence must match CPU QSA reference token-for-token"
    );
    assert_eq!(auto_out.output.text, cpu_out.output.text);
    assert_eq!(auto_out.output.completion_tokens, max_tokens);
    Ok((cpu_model, auto_model, auto_out.generated_ids))
}

#[test]
fn qwen4_dense_non_hc_variant_admitted_and_matches_cpu_short_and_long()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    // 1. Short context (prompt + decode <= budget=64) on dense hc_count=1 Qwen4 with QSA (RMSNorm k_norm + default uniform weights).
    let short_dir = tmp.path().join("dense_short");
    build_qwen4_fixture(
        &short_dir,
        Qwen4FixtureOpts {
            hc_count: 1,
            hc_lowrank: 0,
            include_gdn: false,
            include_ple: false,
            include_qsa: true,
            qsa_variant: QsaTensorVariant {
                with_weights_proj: false,
                with_k_norm_bias: false,
            },
            num_experts: 0,
            top_k: 0,
            indexer_budget: 64,
            indexer_compress_ratio: 2,
        },
    )?;
    let (_, _, _) = run_metal_vs_cpu_parity_case(&short_dir, "qwen4-dense-short", "hello", 6, 1)?;

    // 2. Long context (prompt > budget=6) exercising sparse QSA top-k (with k_norm.bias + weights_proj),
    //    batched prefill, multi-slot QSA isolation, and spec verify.
    let long_dir = tmp.path().join("dense_long");
    build_qwen4_fixture(
        &long_dir,
        Qwen4FixtureOpts {
            hc_count: 1,
            hc_lowrank: 0,
            include_gdn: false,
            include_ple: false,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 0,
            top_k: 0,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;
    let prompt = "hello world\nh\ne\nl\nl\no\nw\no\nr\nl\nd\n";
    let (_, auto_model, base_ids) =
        run_metal_vs_cpu_parity_case(&long_dir, "qwen4-dense-long", prompt, 8, 8)?;

    if let Some(graph) = auto_model.metal_graph() {
        let tokens: Vec<u32> = (0..12u32).map(|i| i % 14).collect();
        graph.reset_kv(false);
        let mut seq_logits = vec![0.0f32; 16];
        for (p, &tok) in tokens.iter().enumerate() {
            let is_last = p + 1 == tokens.len();
            let _ = graph.forward_token(tok, p, is_last.then_some(seq_logits.as_mut_slice()))?;
        }
        graph.reset_kv(false);
        let mut batch_logits = vec![0.0f32; 16];
        let batch_arg = graph.prefill_tokens(&tokens, 0, Some(&mut batch_logits))?;
        let diff = max_abs_diff(&batch_logits, &seq_logits)?;
        assert!(diff < 5e-3, "dense QSA batched prefill max_abs_diff {diff} >= 5e-3");
        assert_eq!(batch_arg, argmax_slice(&seq_logits)?);

        // Multi-slot QSA cache isolation & reset_kv_slot on non-GDN graph.
        if graph.kv_slot_count() > 1 {
            graph.select_kv_slot(0)?;
            graph.reset_kv_slot(0, true)?;
            for (p, &tok) in tokens.iter().enumerate() {
                let _ = graph.forward_token(tok, p, None)?;
            }
            let mut slot0_logits = vec![0.0f32; 16];
            let slot0_next = graph.forward_token(3, tokens.len(), Some(&mut slot0_logits))?;

            graph.select_kv_slot(1)?;
            graph.reset_kv_slot(1, true)?;
            for (p, &tok) in tokens.iter().enumerate() {
                let _ = graph.forward_token((tok + 5) % 14, p, None)?;
            }
            let mut slot1_logits = vec![0.0f32; 16];
            let _ = graph.forward_token(4, tokens.len(), Some(&mut slot1_logits))?;
            assert!(
                max_abs_diff(&slot0_logits, &slot1_logits)? > 1e-3,
                "independent QSA slots must diverge on different prefixes"
            );

            graph.select_kv_slot(0)?;
            let mut slot0_cont = vec![0.0f32; 16];
            let slot0_cont_next = graph.forward_token(5, tokens.len() + 1, Some(&mut slot0_cont))?;

            graph.reset_kv_slot(0, true)?;
            for (p, &tok) in tokens.iter().enumerate() {
                let _ = graph.forward_token(tok, p, None)?;
            }
            let mut clean_next = vec![0.0f32; 16];
            assert_eq!(graph.forward_token(3, tokens.len(), Some(&mut clean_next))?, slot0_next);
            assert!(max_abs_diff(&clean_next, &slot0_logits)? < 1e-4);
            let mut clean_cont = vec![0.0f32; 16];
            assert_eq!(graph.forward_token(5, tokens.len() + 1, Some(&mut clean_cont))?, slot0_cont_next);
            assert!(max_abs_diff(&clean_cont, &slot0_cont)? < 1e-4);
        }
    }

    // Speculative verification with mismatched Predicted Outputs matches baseline Greedy 100%.
    let mut wrong_pred = base_ids.clone();
    let mid = wrong_pred.len() / 2;
    wrong_pred[mid] = (wrong_pred[mid] + 1) % 14;
    let spec_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 5)
        .with_predicted_tokens(wrong_pred);
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let radix = RadixPrefixCache::new(auto_dev, 16, None);
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: prompt.to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 8,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let spec_out = auto_model.generate_chat_speculative(
        &radix,
        &greedy_request(&msgs, &params, &env, &cancel),
        &spec_cfg,
        |_| {},
    )?;
    assert_eq!(spec_out.generated_ids, base_ids);
    assert!(spec_out.spec_verify_steps > 0);
    assert!(spec_out.spec_rollbacks >= 1);
    Ok(())
}

#[test]
fn qwen4_full_hc_gdn_ple_qsa_short_long_and_batched_prefill_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    // 1. Short context (budget=64 >= seq_len) with full HC + GDN + PLE + QSA + Shared-Gate MoE.
    let short_dir = tmp.path().join("full_short");
    build_qwen4_fixture(
        &short_dir,
        Qwen4FixtureOpts {
            hc_count: 4,
            hc_lowrank: 16,
            include_gdn: true,
            include_ple: true,
            include_qsa: true,
            qsa_variant: QsaTensorVariant {
                with_weights_proj: false,
                with_k_norm_bias: false,
            },
            num_experts: 4,
            top_k: 2,
            indexer_budget: 64,
            indexer_compress_ratio: 2,
        },
    )?;
    let (_, _, _) = run_metal_vs_cpu_parity_case(&short_dir, "qwen4-full-short", "hello", 6, 1)?;

    // 2. Long context (budget=6 < seq_len) exercising GDN + QSA coarse/fine sparse + PLE + MoE.
    let long_dir = tmp.path().join("full_long");
    build_qwen4_fixture(
        &long_dir,
        Qwen4FixtureOpts {
            hc_count: 4,
            hc_lowrank: 16,
            include_gdn: true,
            include_ple: true,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 4,
            top_k: 2,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;
    let prompt = "hello world\nh\ne\nl\nl\no\nw\no\nr\nl\nd\n";
    let (_, full_auto, _) =
        run_metal_vs_cpu_parity_case(&long_dir, "qwen4-full-long", prompt, 8, 8)?;

    // 3. Direct batch_size=10 (> 8 to exercise GDN WY chunk + QSA sparse + PLE conv ring + HC).
    if let Some(sparse_graph) = full_auto.metal_graph() {
        let dense_same_weights_dir = tmp.path().join("full_dense_same");
        build_qwen4_fixture(
            &dense_same_weights_dir,
            Qwen4FixtureOpts {
                hc_count: 4,
                hc_lowrank: 16,
                include_gdn: true,
                include_ple: true,
                include_qsa: true,
                qsa_variant: QsaTensorVariant::default(),
                num_experts: 4,
                top_k: 2,
                indexer_budget: 64,
                indexer_compress_ratio: 2,
            },
        )?;
        let dense_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let dense_cmp = CausalLmModel::load_with_quant(
            &dense_dev,
            "qwen4-full-dense-cmp".to_owned(),
            &dense_same_weights_dir,
            None,
            ModelArchConfig::from_model_dir(&dense_same_weights_dir)?,
            QuantizationMode::W8HadamardAuto,
        )?;
        let tokens: Vec<u32> = (0..10u32).map(|i| (i * 3 + 1) % 14).collect();
        let ple_vec = make_f32(64, 99, 0.05);
        // P1-13 guard: Qwen4 PLE models reject multi-token prefill_tokens to prevent single-vector broadcast corruption.
        sparse_graph.reset_kv(false);
        sparse_graph.set_qwen4_ple_layer_embed(1, &ple_vec)?;
        let mut rejected_logits = vec![0.0f32; 16];
        assert!(
            sparse_graph
                .prefill_tokens(&tokens, 0, Some(&mut rejected_logits))
                .is_err(),
            "Qwen4 PLE model must reject multi-token prefill_tokens to prevent single-vector PLE broadcast"
        );

        // Sequential per-token PLE forward still diverges meaningfully between sparse (budget=6) and dense (budget=64).
        sparse_graph.reset_kv(false);
        let mut seq_logits = vec![0.0f32; 16];
        for (p, &tok) in tokens.iter().enumerate() {
            sparse_graph.set_qwen4_ple_layer_embed(1, &ple_vec)?;
            let is_last = p + 1 == tokens.len();
            let _ = sparse_graph.forward_token(tok, p, is_last.then_some(seq_logits.as_mut_slice()))?;
        }
        if let Some(dg) = dense_cmp.metal_graph() {
            dg.reset_kv(false);
            let mut dense_logits = vec![0.0f32; 16];
            for (p, &tok) in tokens.iter().enumerate() {
                dg.set_qwen4_ple_layer_embed(1, &ple_vec)?;
                let is_last = p + 1 == tokens.len();
                let _ = dg.forward_token(tok, p, is_last.then_some(dense_logits.as_mut_slice()))?;
            }
            let qsa_effect = max_abs_diff(&seq_logits, &dense_logits)?;
            assert!(
                qsa_effect > 1e-4,
                "sparse QSA (budget=6) must genuinely diverge from dense (budget=64) at seq_len=10 (diff={qsa_effect})"
            );
        }

        // Non-PLE full HC+GDN+QSA+MoE batched prefill parity (batch_size=10 vs per-token forward).
        let batched_dir = tmp.path().join("full_hc_gdn_qsa_batched");
        build_qwen4_fixture(
            &batched_dir,
            Qwen4FixtureOpts {
                hc_count: 4,
                hc_lowrank: 16,
                include_gdn: true,
                include_ple: false,
                include_qsa: true,
                qsa_variant: QsaTensorVariant::default(),
                num_experts: 4,
                top_k: 2,
                indexer_budget: 6,
                indexer_compress_ratio: 2,
            },
        )?;
        let batched_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let batched_model = CausalLmModel::load_with_quant(
            &batched_dev,
            "qwen4-full-batched".to_owned(),
            &batched_dir,
            None,
            ModelArchConfig::from_model_dir(&batched_dir)?,
            QuantizationMode::W8HadamardAuto,
        )?;
        if let Some(bg) = batched_model.metal_graph() {
            bg.reset_kv(false);
            let mut bg_seq_logits = vec![0.0f32; 16];
            for (p, &tok) in tokens.iter().enumerate() {
                let is_last = p + 1 == tokens.len();
                let _ = bg.forward_token(tok, p, is_last.then_some(bg_seq_logits.as_mut_slice()))?;
            }
            bg.reset_kv(false);
            let mut bg_batch_logits = vec![0.0f32; 16];
            let bg_batch_arg = bg.prefill_tokens(&tokens, 0, Some(&mut bg_batch_logits))?;
            let diff = max_abs_diff(&bg_batch_logits, &bg_seq_logits)?;
            assert!(
                diff < 5e-3,
                "full HC+GDN+QSA+MoE batched prefill max_abs_diff {diff} >= 5e-3"
            );
            assert_eq!(bg_batch_arg, argmax_slice(&bg_seq_logits)?);
        }
    }
    Ok(())
}

#[test]
fn qwen4_speculative_verify_and_shadow_rollback_closure()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    // Part A: Full E2E speculative Predicted Outputs verify & rollback on Qwen4 HC + GDN + QSA + MoE.
    let spec_dir = tmp.path().join("hc_gdn_qsa_moe");
    build_qwen4_fixture(
        &spec_dir,
        Qwen4FixtureOpts {
            hc_count: 4,
            hc_lowrank: 16,
            include_gdn: true,
            include_ple: false,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 4,
            top_k: 2,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;
    let prompt = "hello world\nh\ne\nl\nl\no\nw\no\nr\nl\nd\n";
    let (cpu_model, auto_model, base_ids) =
        run_metal_vs_cpu_parity_case(&spec_dir, "qwen4-spec-e2e", prompt, 8, 8)?;
    let mut wrong_pred = base_ids.clone();
    let mid = wrong_pred.len() / 2;
    wrong_pred[mid] = (wrong_pred[mid] + 1) % 14;
    if mid + 1 < wrong_pred.len() {
        wrong_pred[mid + 1] = (wrong_pred[mid + 1] + 2) % 14;
    }
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let radix = RadixPrefixCache::new(auto_dev, 16, None);
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: prompt.to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 8,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let spec_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 5)
        .with_predicted_tokens(wrong_pred);
    let spec_out = auto_model.generate_chat_speculative(
        &radix,
        &greedy_request(&msgs, &params, &env, &cancel),
        &spec_cfg,
        |_| {},
    )?;
    assert_eq!(spec_out.generated_ids, base_ids);
    assert!(spec_out.spec_verify_steps > 0);
    assert!(spec_out.spec_rollbacks >= 1);

    // Also verify MetalCausalGraph::verify_tokens parity on the same HC + GDN + QSA + MoE graph.
    if let Some(graph) = auto_model.metal_graph() {
        let prefix: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6];
        let cand: Vec<u32> = vec![7, 8, 9, 10];
        graph.reset_kv(false);
        for (p, &tok) in prefix.iter().enumerate() {
            let _ = graph.forward_token(tok, p, None)?;
        }
        let mut seq_args = Vec::with_capacity(cand.len());
        for (i, &tok) in cand.iter().enumerate() {
            seq_args.push(graph.forward_token(tok, prefix.len() + i, None)?);
        }
        graph.reset_kv(false);
        for (p, &tok) in prefix.iter().enumerate() {
            let _ = graph.forward_token(tok, p, None)?;
        }
        let verify_args = graph.verify_tokens(&cand, prefix.len())?;
        assert_eq!(verify_args, seq_args);
    }
    drop(cpu_model);

    // Part B: Direct device Shadow capture + rollback closure on full HC + GDN + PLE + QSA + MoE
    // across a compress_ratio=2 block boundary (> budget=6), verifying zero state drift.
    let ple_dir = tmp.path().join("full_ple_shadow");
    build_qwen4_fixture(
        &ple_dir,
        Qwen4FixtureOpts {
            hc_count: 4,
            hc_lowrank: 16,
            include_gdn: true,
            include_ple: true,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 4,
            top_k: 2,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;
    let ple_arch = ModelArchConfig::from_model_dir(&ple_dir)?;
    let ple_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let ple_model = CausalLmModel::load_with_quant(
        &ple_dev,
        "qwen4-ple-shadow".to_owned(),
        &ple_dir,
        None,
        ple_arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    if let Some(graph) = ple_model.metal_graph() {
        let prefix: Vec<u32> = (0..7u32).collect(); // odd length: last block (blk 3) is half-full!
        let tail: Vec<u32> = vec![7, 8, 9, 10];
        let wrong_draft: Vec<u32> = vec![11, 12, 13];
        let ple_step = |step: usize| make_f32(64, 200 + step, 0.06);

        graph.reset_kv(false);
        for (p, &tok) in prefix.iter().enumerate() {
            graph.set_qwen4_ple_layer_embed(1, &ple_step(p))?;
            let _ = graph.forward_token(tok, p, None)?;
        }
        let mut expected_logits = Vec::with_capacity(tail.len());
        let mut expected_toks = Vec::with_capacity(tail.len());
        for (i, &tok) in tail.iter().enumerate() {
            let p = prefix.len() + i;
            graph.set_qwen4_ple_layer_embed(1, &ple_step(p))?;
            let mut row = vec![0.0f32; 16];
            let arg = graph.forward_token(tok, p, Some(&mut row))?;
            expected_toks.push(arg);
            expected_logits.push(row);
        }

        graph.reset_kv(false);
        for (p, &tok) in prefix.iter().enumerate() {
            graph.set_qwen4_ple_layer_embed(1, &ple_step(p))?;
            let _ = graph.forward_token(tok, p, None)?;
        }
        graph.capture_state_shadow()?;
        // Pollute QSA (crossing block boundary 7 -> 8,9), GDN SSM/conv, and q4PleConvRing.
        for (i, &wtok) in wrong_draft.iter().enumerate() {
            let p = prefix.len() + i;
            graph.set_qwen4_ple_layer_embed(1, &make_f32(64, 500 + i, 0.5))?;
            let _ = graph.forward_token(wtok, p, None)?;
        }
        graph.rollback_state_shadow()?;

        for (i, &tok) in tail.iter().enumerate() {
            let p = prefix.len() + i;
            graph.set_qwen4_ple_layer_embed(1, &ple_step(p))?;
            let mut got = vec![0.0f32; 16];
            let arg = graph.forward_token(tok, p, Some(&mut got))?;
            assert_eq!(arg, expected_toks[i], "post-rollback token argmax drifted at step {i}");
            let diff = max_abs_diff(&got, &expected_logits[i])?;
            assert!(diff < 1e-4, "post-rollback logits drifted by {diff} at step {i}");
        }
    }
    Ok(())
}

#[test]
fn moe_over_256_experts_384e_unlocked_on_metal_single_and_batched()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    // 1. Standard (non-HC) 384E + QSA MoE on Metal (single + batch >= 8).
    let dir_384 = tmp.path().join("qwen4_384e");
    build_qwen4_fixture(
        &dir_384,
        Qwen4FixtureOpts {
            hc_count: 1,
            hc_lowrank: 0,
            include_gdn: false,
            include_ple: false,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 384,
            top_k: 2,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;

    let prompt = "hello world\nh\ne\nl\nl\no\nw\no\nr\nl\nd\n";
    let (_, auto_model, _) =
        run_metal_vs_cpu_parity_case(&dir_384, "qwen4-384e", prompt, 4, 8)?;
    if let Some(graph) = auto_model.metal_graph() {
        let tokens: Vec<u32> = (0..10u32).map(|i| i % 14).collect();
        graph.reset_kv(false);
        let mut seq_logits = vec![0.0f32; 16];
        for (p, &tok) in tokens.iter().enumerate() {
            let is_last = p + 1 == tokens.len();
            let _ = graph.forward_token(tok, p, is_last.then_some(seq_logits.as_mut_slice()))?;
        }
        graph.reset_kv(false);
        let mut batch_logits = vec![0.0f32; 16];
        let batch_arg = graph.prefill_tokens(&tokens, 0, Some(&mut batch_logits))?;
        let diff = max_abs_diff(&batch_logits, &seq_logits)?;
        assert!(diff < 5e-3, "384E batched prefill max_abs_diff {diff} >= 5e-3");
        assert_eq!(batch_arg, argmax_slice(&seq_logits)?);
    }

    // 2. Qwen4 HC=4 + GDN + QSA + Shared-Gate 384E MoE on Metal (g_qwen4_router_topk + batched prefill).
    let dir_q4_384 = tmp.path().join("qwen4_hc_384e");
    build_qwen4_fixture(
        &dir_q4_384,
        Qwen4FixtureOpts {
            hc_count: 4,
            hc_lowrank: 16,
            include_gdn: true,
            include_ple: false,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 384,
            top_k: 2,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;
    let (_, q4_384_auto, _) =
        run_metal_vs_cpu_parity_case(&dir_q4_384, "qwen4-hc-384e", prompt, 4, 8)?;
    if let Some(graph) = q4_384_auto.metal_graph() {
        let tokens: Vec<u32> = (0..10u32).map(|i| (i * 2 + 1) % 14).collect();
        graph.reset_kv(false);
        let mut seq_logits = vec![0.0f32; 16];
        for (p, &tok) in tokens.iter().enumerate() {
            let is_last = p + 1 == tokens.len();
            let _ = graph.forward_token(tok, p, is_last.then_some(seq_logits.as_mut_slice()))?;
        }
        graph.reset_kv(false);
        let mut batch_logits = vec![0.0f32; 16];
        let batch_arg = graph.prefill_tokens(&tokens, 0, Some(&mut batch_logits))?;
        let diff = max_abs_diff(&batch_logits, &seq_logits)?;
        assert!(diff < 5e-3, "Qwen4 HC 384E batched prefill max_abs_diff {diff} >= 5e-3");
        assert_eq!(batch_arg, argmax_slice(&seq_logits)?);
    }
    Ok(())
}

#[test]
fn qwen4_pure_qsa_no_gdn_speculative_rollback_and_multislot_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("pure_qsa_hc");
    build_qwen4_fixture(
        &dir,
        Qwen4FixtureOpts {
            hc_count: 4,
            hc_lowrank: 16,
            include_gdn: false,
            include_ple: false,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 4,
            top_k: 2,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;

    let prompt = "hello world\nh\ne\nl\nl\no\nw\no\nr\nl\nd\n";
    let (_cpu_model, auto_model, base_ids) =
        run_metal_vs_cpu_parity_case(&dir, "qwen4-pure-qsa-hc", prompt, 10, 8)?;

    // Step 1 #5: non-GDN, non-PLE Qwen4 HC + QSA unlocks multi-slot KV/QSA isolation.
    if let Some(graph) = auto_model.metal_graph() {
        assert!(
            graph.kv_slot_count() > 1,
            "non-GDN, non-PLE Qwen4 HC + QSA should unlock multi-slot KV/QSA serving"
        );
        let tokens: Vec<u32> = (0..12u32).map(|i| i % 14).collect();
        graph.select_kv_slot(0)?;
        graph.reset_kv_slot(0, true)?;
        for (p, &tok) in tokens.iter().enumerate() {
            let _ = graph.forward_token(tok, p, None)?;
        }
        let mut slot0_logits = vec![0.0f32; 16];
        let slot0_next = graph.forward_token(3, tokens.len(), Some(&mut slot0_logits))?;

        graph.select_kv_slot(1)?;
        graph.reset_kv_slot(1, true)?;
        for (p, &tok) in tokens.iter().enumerate() {
            let _ = graph.forward_token((tok + 7) % 14, p, None)?;
        }
        let mut slot1_logits = vec![0.0f32; 16];
        let _ = graph.forward_token(4, tokens.len(), Some(&mut slot1_logits))?;
        assert!(
            max_abs_diff(&slot0_logits, &slot1_logits)? > 1e-3,
            "independent Qwen4 HC + QSA slots must diverge on different prefixes"
        );

        graph.select_kv_slot(0)?;
        let mut slot0_cont = vec![0.0f32; 16];
        let slot0_cont_next = graph.forward_token(5, tokens.len() + 1, Some(&mut slot0_cont))?;

        graph.reset_kv_slot(0, true)?;
        for (p, &tok) in tokens.iter().enumerate() {
            let _ = graph.forward_token(tok, p, None)?;
        }
        let mut clean_next = vec![0.0f32; 16];
        assert_eq!(
            graph.forward_token(3, tokens.len(), Some(&mut clean_next))?,
            slot0_next
        );
        assert!(max_abs_diff(&clean_next, &slot0_logits)? < 1e-4);
        let mut clean_cont = vec![0.0f32; 16];
        assert_eq!(
            graph.forward_token(5, tokens.len() + 1, Some(&mut clean_cont))?,
            slot0_cont_next
        );
        assert!(max_abs_diff(&clean_cont, &slot0_cont)? < 1e-4);
    }

    // Step 1 #1: Pure QSA (no GDN) speculative rejection across compress_ratio=2 block boundaries
    // must capture & roll back QSA shadow state (`qsaTokenKeys`/`qsaBlockKeys`/`qsaSeqLen`).
    let wrong_forced: Vec<u32> = (0..4usize)
        .map(|i| (base_ids[i.min(base_ids.len() - 1)] + 3 + i as u32) % 14)
        .collect();
    let mut wrong_pred = base_ids.clone();
    for (idx, tok) in wrong_pred.iter_mut().enumerate().skip(1) {
        if idx % 2 == 1 {
            *tok = (*tok + 5) % 14;
        }
    }
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let radix = RadixPrefixCache::new(auto_dev, 16, None);
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: prompt.to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 10,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut spec_cfg = SpecOffloadConfig::with_source(SpecDraftSource::PromptLookup, 5)
        .with_predicted_tokens(wrong_pred);
    spec_cfg.forced_draft_tokens = Some(wrong_forced);
    let spec_out = auto_model.generate_chat_speculative(
        &radix,
        &greedy_request(&msgs, &params, &env, &cancel),
        &spec_cfg,
        |_| {},
    )?;
    assert!(spec_out.spec_verify_steps > 0);
    assert!(spec_out.spec_rollbacks >= 1);
    assert_eq!(
        spec_out.generated_ids, base_ids,
        "pure-QSA speculative rejection must roll back QSA state and match CPU Greedy 100%"
    );
    Ok(())
}

#[test]
fn qwen4_non_ple_hc_batched_prefill_with_gdn_anchors_matches_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("hc_gdn_qsa_no_ple");
    build_qwen4_fixture(
        &dir,
        Qwen4FixtureOpts {
            hc_count: 4,
            hc_lowrank: 16,
            include_gdn: true,
            include_ple: false,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 4,
            top_k: 2,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;

    // Multi-turn conversation so GDN checkpoint capture (`TurnEnd` + `SystemPromptEnd`) runs on
    // the unlocked batched prefill path (`prefill_metal_with_gdn_checkpoints` -> `prefill_tokens`).
    let turn1 = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world\nh\ne\nl\nl\no\nw\no\nr\nl\nd\n".to_owned(),
    }];
    let turn2 = vec![
        turn1[0].clone(),
        ChatMessageInput {
            role: "assistant".to_owned(),
            content: "hello".to_owned(),
        },
        ChatMessageInput {
            role: "user".to_owned(),
            content: "world\nh\ne\nl\nl\no\n".to_owned(),
        },
    ];
    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let arch = ModelArchConfig::from_model_dir(&dir)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "q4-batch-cpu".to_owned(),
        &dir,
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "q4-batch-auto".to_owned(),
        &dir,
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;
    if auto_dev.backend() == AccelBackend::Metal {
        assert_eq!(auto_model.active_execution_backend(), AccelBackend::Metal);
        assert!(auto_model.metal_graph().is_some());
    }
    let cpu_radix = RadixPrefixCache::new(cpu_dev, 16, None);
    let auto_radix = RadixPrefixCache::new(auto_dev, 16, None);
    let params = SamplingParams {
        max_tokens: 6,
        temperature: 0.0,
        ..Default::default()
    };
    let env_reuse = EngineSubmitEnvelope {
        no_disk_cache: false,
        cache_salt: "q4-batch-anchors".to_owned(),
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    for (label, msgs) in [("turn1", &turn1), ("turn2", &turn2)] {
        let req = greedy_request(msgs, &params, &env_reuse, &cancel);
        let cpu_out = cpu_model.generate_chat_speculative(
            &cpu_radix,
            &req,
            &SpecOffloadConfig::disabled(),
            |_| {},
        )?;
        let auto_out = auto_model.generate_chat_speculative(
            &auto_radix,
            &req,
            &SpecOffloadConfig::disabled(),
            |_| {},
        )?;
        assert_eq!(
            auto_out.generated_ids, cpu_out.generated_ids,
            "{label}: non-PLE Qwen4 HC batched prefill with GDN anchors must match CPU Greedy 100%"
        );
    }
    Ok(())
}

#[test]
fn qwen4_ple_non_w4_w8_float_mode_stays_on_metal_gpu_and_matches_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("q4_ple_fp8_float");
    std::fs::create_dir_all(&dir)?;
    write_test_tokenizer(&dir)?;

    let vocab = 16usize;
    let h = 64usize;
    let hc = 4usize;
    let hc_h = hc * h;
    let lr = 16usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 16usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let inter = 64usize;

    let cfg = r#"{
        "model_type": "qwen4",
        "architectures": ["Qwen4ForCausalLM"],
        "vocab_size": 16,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "eos_token_id": 15,
        "hidden_act": "silu",
        "attn_output_gate": true,
        "hc_count": 4,
        "hc_lowrank": 16,
        "layer_types": ["full_attention", "full_attention"],
        "ple_layer_ids": [2],
        "ple_embed_dim": 64,
        "ple_conv_kernel_size": 2,
        "ngram_size": 3,
        "heads_per_ngram": 4,
        "rope_theta": 100000.0
    }"#;
    std::fs::write(dir.join("config.json"), cfg)?;

    let mut embed = make_f32(vocab * h, 1, 0.045);
    embed[14 * h..16 * h].iter_mut().for_each(|v| *v *= 0.02);
    let mut tensors = Vec::new();
    push_f32(&mut tensors, "model.embed_tokens.weight", vec![vocab, h], embed);
    push_f32(
        &mut tensors,
        "model.hyper_connection_mixer.hc_norm.weight",
        vec![hc_h],
        vec![0.0; hc_h],
    );
    push_f32(
        &mut tensors,
        "model.hyper_connection_mixer.input_mix_weight_down.weight",
        vec![lr, hc_h],
        make_f32(lr * hc_h, 3, 0.03),
    );
    push_f32(
        &mut tensors,
        "model.hyper_connection_mixer.input_mix_weight_up.weight",
        vec![hc_h, lr],
        make_f32(hc_h * lr, 4, 0.03),
    );

    for l in 0..2usize {
        let p = format!("model.layers.{l}");
        let sb = 30 + l * 30;
        for kind in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let k_off = if kind.starts_with("attn") { 0 } else { 4 };
            push_f32(&mut tensors, format!("{p}.{kind}.hc_norm.weight"), vec![hc_h], vec![0.0; hc_h]);
            push_f32(
                &mut tensors,
                format!("{p}.{kind}.input_mix_weight_down.weight"),
                vec![lr, hc_h],
                make_f32(lr * hc_h, sb + k_off, 0.03),
            );
            push_f32(
                &mut tensors,
                format!("{p}.{kind}.input_mix_weight_up.weight"),
                vec![hc_h, lr],
                make_f32(hc_h * lr, sb + k_off + 1, 0.03),
            );
            push_f32(
                &mut tensors,
                format!("{p}.{kind}.block_inject_weight.weight"),
                vec![hc, hc_h],
                make_f32(hc * hc_h, sb + k_off + 2, 0.04),
            );
        }
        if l == 1 {
            let pp = format!("{p}.ple");
            let ep = format!("{pp}.ple_embedding");
            push_i64(&mut tensors, format!("{ep}.layer_multipliers"), vec![3], vec![1, 5, 11]);
            push_i64(&mut tensors, format!("{ep}.ngram_heads_vocab_sizes"), vec![8], vec![16; 8]);
            push_i64(
                &mut tensors,
                format!("{ep}.ngram_heads_offsets"),
                vec![8],
                vec![0, 16, 32, 48, 64, 80, 96, 112],
            );
            push_f32(
                &mut tensors,
                format!("{ep}.ngram_embedding.weight"),
                vec![128, 8],
                make_f32(128 * 8, sb + 7, 0.04),
            );
            // Non-W4/W8 PLE projections (native FP8 E4M3) that previously forced full-model CPU fallback!
            push_fp8_linear(&mut tensors, format!("{pp}.key_proj.weight"), hc_h, 64, sb + 8, 0.02);
            push_fp8_linear(&mut tensors, format!("{pp}.value_proj.weight"), h, 64, sb + 9, 0.02);
            push_f32(&mut tensors, format!("{pp}.norm_key.weight"), vec![hc_h], vec![0.0; hc_h]);
            push_f32(&mut tensors, format!("{pp}.norm_query.weight"), vec![hc_h], vec![0.0; hc_h]);
            push_f32(&mut tensors, format!("{pp}.norm_conv.weight"), vec![hc_h], vec![0.0; hc_h]);
            push_f32(
                &mut tensors,
                format!("{pp}.conv1d.weight"),
                vec![hc_h, 1, 2],
                make_f32(hc_h * 2, sb + 10, 0.04),
            );
        }
        let sp = format!("{p}.self_attn");
        push_fp8_linear(&mut tensors, format!("{sp}.q_proj.weight"), 2 * q_dim, h, sb + 11, 0.02);
        push_fp8_linear(&mut tensors, format!("{sp}.k_proj.weight"), kv_dim, h, sb + 12, 0.02);
        push_fp8_linear(&mut tensors, format!("{sp}.v_proj.weight"), kv_dim, h, sb + 13, 0.02);
        push_fp8_linear(&mut tensors, format!("{sp}.o_proj.weight"), h, q_dim, sb + 14, 0.02);
        push_f32(&mut tensors, format!("{sp}.q_norm.weight"), vec![head_dim], vec![0.0; head_dim]);
        push_f32(&mut tensors, format!("{sp}.k_norm.weight"), vec![head_dim], vec![0.0; head_dim]);

        push_fp8_linear(&mut tensors, format!("{p}.mlp.gate_proj.weight"), inter, h, sb + 19, 0.02);
        push_fp8_linear(&mut tensors, format!("{p}.mlp.up_proj.weight"), inter, h, sb + 20, 0.02);
        push_fp8_linear(&mut tensors, format!("{p}.mlp.down_proj.weight"), h, inter, sb + 21, 0.02);
    }
    write_safetensors_typed(&dir.join("model.safetensors"), &tensors)?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    let arch = ModelArchConfig::from_model_dir(&dir)?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "q4-ple-fp8-cpu".to_owned(),
        &dir,
        None,
        arch.clone(),
        QuantizationMode::Float,
    )?;
    let auto_model = CausalLmModel::load_with_quant(
        &auto_dev,
        "q4-ple-fp8-auto".to_owned(),
        &dir,
        None,
        arch,
        QuantizationMode::Float,
    )?;
    if auto_dev.backend() == AccelBackend::Metal {
        assert_eq!(
            auto_model.active_execution_backend(),
            AccelBackend::Metal,
            "Qwen4-PLE with non-W4/W8 (FP8) projections under QuantizationMode::Float must stay on Metal GPU"
        );
        assert!(
            auto_model.metal_graph().is_some(),
            "Qwen4-PLE with non-W4/W8 projections must build MetalCausalGraph"
        );
    }

    let cpu_radix = RadixPrefixCache::new(cpu_dev, 16, None);
    let auto_radix = RadixPrefixCache::new(auto_dev, 16, None);
    let msgs = vec![ChatMessageInput {
        role: "user".to_owned(),
        content: "hello world".to_owned(),
    }];
    let params = SamplingParams {
        max_tokens: 8,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let req = greedy_request(&msgs, &params, &env, &cancel);
    let cpu_out = cpu_model.generate_chat_speculative(
        &cpu_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    let auto_out = auto_model.generate_chat_speculative(
        &auto_radix,
        &req,
        &SpecOffloadConfig::disabled(),
        |_| {},
    )?;
    assert_eq!(auto_out.generated_ids.len(), 8);
    assert_eq!(
        auto_out.generated_ids, cpu_out.generated_ids,
        "Qwen4-PLE FP8 GPU execution must match CPU Greedy token-for-token"
    );
    Ok(())
}

#[test]
fn qwen4_ple_batched_prefill_matches_single_token_and_cpu_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    build_qwen4_fixture(
        tmp.path(),
        Qwen4FixtureOpts {
            hc_count: 4,
            hc_lowrank: 16,
            include_gdn: true,
            include_ple: true,
            include_qsa: true,
            qsa_variant: QsaTensorVariant::default(),
            num_experts: 4,
            top_k: 2,
            indexer_budget: 6,
            indexer_compress_ratio: 2,
        },
    )?;

    let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
    let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
    if !matches!(auto_dev.backend(), AccelBackend::Metal | AccelBackend::Cuda) {
        return Ok(());
    }

    let arch = ModelArchConfig::from_model_dir(tmp.path())?;
    let cpu_model = CausalLmModel::load_with_quant(
        &cpu_dev,
        "qwen4-ple-batch-cpu".to_owned(),
        tmp.path(),
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let gpu_a = CausalLmModel::load_with_quant(
        &auto_dev,
        "qwen4-ple-batch-seq".to_owned(),
        tmp.path(),
        None,
        arch.clone(),
        QuantizationMode::W8HadamardAuto,
    )?;
    let gpu_b = CausalLmModel::load_with_quant(
        &auto_dev,
        "qwen4-ple-batch-gpu".to_owned(),
        tmp.path(),
        None,
        arch,
        QuantizationMode::W8HadamardAuto,
    )?;

    let graph_seq = gpu_a
        .metal_graph()
        .ok_or("expected Metal GPU graph for Qwen4-PLE sequential baseline")?;
    let graph_batch = gpu_b
        .metal_graph()
        .ok_or("expected Metal GPU graph for Qwen4-PLE batched prefill")?;
    assert!(
        graph_batch.supports_prefill_tokens_ple(),
        "Qwen4-PLE Metal graph must advertise supports_prefill_tokens_ple()"
    );

    let tokens: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 2];
    let ple_dim = 64usize;
    let mut ple_batch = Vec::with_capacity(tokens.len() * ple_dim);
    let mut seq_logits = vec![0.0_f32; 16];
    for (pos, &tok) in tokens.iter().enumerate() {
        let ple_vec = make_f32(ple_dim, 900 + pos * 7, 0.4);
        ple_batch.extend_from_slice(&ple_vec);
        graph_seq.set_qwen4_ple_layer_embed(1, &ple_vec)?;
        let out = if pos + 1 == tokens.len() {
            Some(seq_logits.as_mut_slice())
        } else {
            None
        };
        let _ = graph_seq.forward_token(tok, pos, out)?;
    }

    let mut batch_logits = vec![0.0_f32; 16];
    let batch_argmax =
        graph_batch.prefill_tokens_ple(&tokens, &ple_batch, 0, Some(batch_logits.as_mut_slice()))?;
    let seq_argmax = argmax_slice(&seq_logits)?;
    let diff = max_abs_diff(&seq_logits, &batch_logits)?;
    assert!(
        diff < 2e-2,
        "Qwen4-PLE batched prefill logits diverged from sequential: max_abs_diff={diff}"
    );
    assert_eq!(
        batch_argmax, seq_argmax,
        "Qwen4-PLE batched prefill argmax mismatch (batch={batch_argmax}, seq={seq_argmax})"
    );

    // Follow-up decode step after batched prefill must also match sequential state (verifies PLE conv ring & GDN/QSA state).
    let next_ple = make_f32(ple_dim, 999, 0.35);
    let mut seq_next = vec![0.0_f32; 16];
    let mut batch_next = vec![0.0_f32; 16];
    graph_seq.set_qwen4_ple_layer_embed(1, &next_ple)?;
    graph_batch.set_qwen4_ple_layer_embed(1, &next_ple)?;
    let _ = graph_seq.forward_token(batch_argmax, tokens.len(), Some(seq_next.as_mut_slice()))?;
    let _ = graph_batch.forward_token(batch_argmax, tokens.len(), Some(batch_next.as_mut_slice()))?;
    let next_diff = max_abs_diff(&seq_next, &batch_next)?;
    assert!(
        next_diff < 2e-2,
        "post-batched-prefill Qwen4-PLE decode diverged: max_abs_diff={next_diff}"
    );

    // Verify GDN recurrent state snapshot/restore works on both Metal and CUDA plugins.
    let gdn_bytes = graph_batch.gdn_state_bytes()?;
    assert!(gdn_bytes > 0, "GDN model must report non-zero gdn_state_bytes");
    let mut gdn_snap = vec![0u8; gdn_bytes];
    graph_batch.gdn_snapshot(&mut gdn_snap)?;
    // Advance one extra step to mutate GDN state, then restore and verify exact bit-identical roundtrip.
    let probe_ple = make_f32(ple_dim, 1024, 0.3);
    graph_batch.set_qwen4_ple_layer_embed(1, &probe_ple)?;
    let _ = graph_batch.forward_token(3, tokens.len() + 1, None)?;
    graph_batch.gdn_restore(&gdn_snap)?;
    let mut gdn_snap_after = vec![0u8; gdn_bytes];
    graph_batch.gdn_snapshot(&mut gdn_snap_after)?;
    assert_eq!(gdn_snap_after, gdn_snap, "GDN snapshot->restore->snapshot must be bit-identical");

    // Full end-to-end 2-turn chat (batched Qwen4 PLE prefill + GDN prefix anchor capture & reuse) vs CPU.
    let cpu_radix = RadixPrefixCache::new(cpu_dev, 16, None);
    let auto_radix = RadixPrefixCache::new(auto_dev, 16, None);
    let params = SamplingParams {
        max_tokens: 6,
        temperature: 0.0,
        ..Default::default()
    };
    let env = EngineSubmitEnvelope {
        no_disk_cache: true,
        ..Default::default()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let turn1 = vec![
        ChatMessageInput {
            role: "system".to_owned(),
            content: "alpha beta gamma".to_owned(),
        },
        ChatMessageInput {
            role: "user".to_owned(),
            content: "hello world".to_owned(),
        },
    ];
    let turn2 = vec![
        ChatMessageInput {
            role: "system".to_owned(),
            content: "alpha beta gamma".to_owned(),
        },
        ChatMessageInput {
            role: "user".to_owned(),
            content: "hello world".to_owned(),
        },
        ChatMessageInput {
            role: "assistant".to_owned(),
            content: "hello".to_owned(),
        },
        ChatMessageInput {
            role: "user".to_owned(),
            content: "alpha".to_owned(),
        },
    ];
    for (turn_idx, msgs) in [&turn1, &turn2].iter().enumerate() {
        let req = greedy_request(msgs, &params, &env, &cancel);
        let cpu_out = cpu_model.generate_chat_speculative(
            &cpu_radix,
            &req,
            &SpecOffloadConfig::disabled(),
            |_| {},
        )?;
        let gpu_out = gpu_b.generate_chat_speculative(
            &auto_radix,
            &req,
            &SpecOffloadConfig::disabled(),
            |_| {},
        )?;
        assert_eq!(
            gpu_out.generated_ids, cpu_out.generated_ids,
            "Qwen4-PLE batched prefill + GDN anchor chat turn {turn_idx} diverged from CPU"
        );
    }
    Ok(())
}
