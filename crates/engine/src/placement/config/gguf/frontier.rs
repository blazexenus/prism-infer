use super::{meta_f32, meta_usize};
use crate::loader::gguf::{GgufStore, GgufValue};

/// Phase 2C frontier architecture metadata extracted from GGUF KV entries and tensor layouts.
pub(super) struct GgufFrontierConfig {
    pub(super) hc_count: usize,
    pub(super) hc_lowrank: usize,
    pub(super) ple_layer_ids: Vec<usize>,
    pub(super) ple_embed_dim: usize,
    pub(super) ple_conv_kernel_size: usize,
    pub(super) ngram_size: usize,
    pub(super) heads_per_ngram: usize,
    pub(super) ngram_vocab_size_base: usize,
    pub(super) make_ngram_vocab_size_divisible_by: usize,
    pub(super) split_ngram_parts: usize,
    pub(super) indexer_budget: usize,
    pub(super) indexer_compress_ratio: usize,
    pub(super) indexer_n_heads: usize,
    pub(super) indexer_kv_heads: usize,
    pub(super) indexer_head_dim: usize,
    pub(super) kv_lora_rank: usize,
    pub(super) q_lora_rank: usize,
    pub(super) qk_nope_head_dim: usize,
    pub(super) qk_rope_head_dim: usize,
    pub(super) v_head_dim: usize,
    pub(super) o_lora_rank: usize,
    pub(super) index_n_heads: usize,
    pub(super) index_head_dim: usize,
    pub(super) index_topk: usize,
    pub(super) compress_ratios: Vec<usize>,
    pub(super) mhc_streams: usize,
    pub(super) mhc_sinkhorn_iters: usize,
    pub(super) engram_layer_ids: Vec<usize>,
    pub(super) engram_ngram_size: usize,
    pub(super) engram_table_dim: usize,
    pub(super) dspark_block_size: usize,
    pub(super) hybrid_override_pattern: Option<String>,
    pub(super) ssm_state_size: usize,
    pub(super) ssm_num_heads: usize,
    pub(super) ssm_head_dim: usize,
    pub(super) ssm_ngroups: usize,
    pub(super) ssm_conv_kernel: usize,
    pub(super) ssm_expand: usize,
    pub(super) no_rope_layers: Vec<bool>,
    pub(super) attn_temperature_tuning: bool,
    pub(super) attn_scale_floor: f32,
    pub(super) attn_scale: f32,
    pub(super) has_attention_sinks: bool,
    pub(super) is_modernbert: bool,
    pub(super) local_attention: Option<usize>,
    pub(super) global_attn_every_n_layers: usize,
    pub(super) local_rope_theta: Option<f32>,
    pub(super) global_rope_theta: Option<f32>,
}

pub(super) struct FrontierParseContext<'a> {
    pub(super) arch: &'a str,
    pub(super) lower: &'a str,
    pub(super) num_layers: usize,
    pub(super) hidden_size: usize,
    pub(super) key_len: Option<usize>,
    pub(super) is_qwen35: bool,
    pub(super) is_qwen4: bool,
}

fn meta_bool(store: &GgufStore, arch: &str, suffixes: &[&str]) -> Option<bool> {
    suffixes.iter().find_map(|suffix| {
        match store.metadata.get(&format!("{arch}.{suffix}")) {
            Some(GgufValue::Bool(b)) => Some(*b),
            Some(v) => v.as_usize().map(|n| n != 0),
            None => None,
        }
    })
}

fn meta_str(store: &GgufStore, arch: &str, suffixes: &[&str]) -> Option<String> {
    suffixes.iter().find_map(|suffix| {
        store
            .metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(GgufValue::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    })
}

fn meta_u32_vec(store: &GgufStore, arch: &str, suffixes: &[&str]) -> Vec<usize> {
    for suffix in suffixes {
        if let Some(arr) = store
            .metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(GgufValue::as_u32_slice)
        {
            return arr.iter().map(|&v| v as usize).collect();
        }
    }
    Vec::new()
}

fn meta_no_rope_layers(store: &GgufStore, arch: &str, num_layers: usize) -> Vec<bool> {
    for suffix in [
        "rope.no_rope_layers",
        "no_rope_layers",
        "attention.no_rope_layers",
    ] {
        if let Some(val) = store.metadata.get(&format!("{arch}.{suffix}")) {
            if let Some(arr) = val.as_bool_slice() {
                return arr.to_vec();
            }
            if let Some(arr) = val.as_u32_slice() {
                return arr.iter().map(|&v| v != 0).collect();
            }
        }
    }
    if let Some(iv) = meta_usize(
        store,
        arch,
        &[
            "rope.no_rope_layer_interval",
            "attention.no_rope_layer_interval",
            "no_rope_layer_interval",
        ],
    ) {
        return (0..num_layers)
            .map(|idx| (idx + 1).is_multiple_of(iv))
            .collect();
    }
    // SmolLM3 GGUF exports omit `smollm3.rope.no_rope_layer_interval` when using the
    // canonical 3:1 RoPE:NoPE architecture default (every 4th layer skips RoPE).
    if arch.eq_ignore_ascii_case("smollm3") && num_layers > 0 {
        return (0..num_layers)
            .map(|idx| (idx + 1).is_multiple_of(4))
            .collect();
    }
    Vec::new()
}

fn infer_qwen4_hc_count(store: &GgufStore, hidden_size: usize) -> Option<usize> {
    if hidden_size == 0 {
        return None;
    }
    let norm = store
        .tensors
        .get("output_hc_norm.weight")
        .or_else(|| store.tensors.get("blk.0.attn_hc_norm.weight"))?;
    let total = norm.dims.first().copied()?;
    if total >= hidden_size && total.is_multiple_of(hidden_size) {
        Some(total / hidden_size)
    } else {
        None
    }
}

fn infer_qwen4_hc_lowrank(store: &GgufStore) -> Option<usize> {
    let down = store
        .tensors
        .get("blk.0.attn_hc_down.weight")
        .or_else(|| store.tensors.get("blk.0.attn_hc_down"))
        .or_else(|| store.tensors.get("output_hc_down.weight"))
        .or_else(|| store.tensors.get("output_hc_down"))?;
    down.dims.get(1).copied().filter(|&v| v > 0)
}

fn infer_qwen4_ple_embed_dim(store: &GgufStore, num_layers: usize) -> Option<usize> {
    for idx in 0..num_layers {
        for cand in [
            format!("blk.{idx}.ple.value_proj.weight"),
            format!("blk.{idx}.ple_value.weight"),
        ] {
            if let Some(t) = store.tensors.get(&cand)
                && let Some(&dim) = t.dims.first()
                && dim > 0
            {
                return Some(dim);
            }
        }
    }
    None
}

/// Parses Phase 2C frontier, Qwen4 `qwen4exp`, MLA/DSA, Mamba-2, NoPE/Sink, and ModernBERT GGUF metadata.
pub(super) fn parse_gguf_frontier_config(
    store: &GgufStore,
    ctx: FrontierParseContext<'_>,
) -> GgufFrontierConfig {
    let FrontierParseContext {
        arch,
        lower,
        num_layers,
        hidden_size,
        key_len,
        is_qwen35,
        is_qwen4,
    } = ctx;

    // 1. Qwen4 (qwen4exp) Hyper-Connections, PLE, and QSA Indexer
    let hc_count = meta_usize(
        store,
        arch,
        &["hc_count", "hc.count", "hyper_connection.count", "hc_streams"],
    )
    .or_else(|| is_qwen4.then(|| infer_qwen4_hc_count(store, hidden_size)).flatten())
    .unwrap_or(1);
    let hc_lowrank = meta_usize(
        store,
        arch,
        &[
            "hc_lowrank",
            "hc.lowrank",
            "hyper_connection.lowrank",
            "hyper_connection.low_rank",
        ],
    )
    .or_else(|| is_qwen4.then(|| infer_qwen4_hc_lowrank(store)).flatten())
    .unwrap_or(0);
    let mut ple_layer_ids = meta_u32_vec(store, arch, &["ple_layer_ids", "ple.layer_ids"]);
    if ple_layer_ids.is_empty() && is_qwen4 {
        let zero_based = meta_u32_vec(store, arch, &["ple.layers"]);
        if !zero_based.is_empty() {
            ple_layer_ids = zero_based.into_iter().map(|i| i.saturating_add(1)).collect();
        }
    }
    if ple_layer_ids.is_empty() && is_qwen4 {
        for idx in 0..num_layers {
            let dot_pfx = format!("blk.{idx}.ple.");
            let us_pfx = format!("blk.{idx}.ple_");
            if store
                .tensors
                .keys()
                .any(|k| k.starts_with(&dot_pfx) || k.starts_with(&us_pfx))
            {
                ple_layer_ids.push(idx + 1);
            }
        }
    }
    let ngram_size_meta = meta_usize(store, arch, &["ngram_size", "ple.ngram_size"]);
    let heads_per_ngram_meta = meta_usize(store, arch, &["heads_per_ngram", "ple.heads_per_ngram"]);
    let ple_embed_dim = meta_usize(
        store,
        arch,
        &["ple_embed_dim", "ple.embed_dim", "ple.head_dim", "ple_head_dim"],
    )
    .or_else(|| {
        if !is_qwen4 {
            return None;
        }
        let per_head = meta_usize(store, arch, &["embedding_length_per_layer_input"])?;
        let ng = ngram_size_meta.unwrap_or(3).max(2);
        let hpn = heads_per_ngram_meta.unwrap_or(8).max(1);
        per_head.checked_mul((ng - 1) * hpn)
    })
    .or_else(|| is_qwen4.then(|| infer_qwen4_ple_embed_dim(store, num_layers)).flatten())
    .unwrap_or(0);
    let has_qwen4_ple = is_qwen4 && (!ple_layer_ids.is_empty() || ple_embed_dim > 0);
    let ple_conv_kernel_size = meta_usize(
        store,
        arch,
        &["ple_conv_kernel_size", "ple.conv_kernel_size", "ple.conv_kernel"],
    )
    .unwrap_or(if has_qwen4_ple { 4 } else { 0 });
    let ngram_size = ngram_size_meta.unwrap_or(if has_qwen4_ple { 3 } else { 0 });
    let heads_per_ngram = heads_per_ngram_meta.unwrap_or(if has_qwen4_ple { 8 } else { 0 });
    let ngram_vocab_size_base = meta_usize(
        store,
        arch,
        &["ngram_vocab_size_base", "ple.ngram_vocab_size_base"],
    )
    .unwrap_or(0);
    let make_ngram_vocab_size_divisible_by = meta_usize(
        store,
        arch,
        &[
            "make_ngram_vocab_size_divisible_by",
            "ple.make_ngram_vocab_size_divisible_by",
        ],
    )
    .unwrap_or(0);
    let split_ngram_parts =
        meta_usize(store, arch, &["split_ngram_parts", "ple.split_ngram_parts"]).unwrap_or(0);

    let raw_compress_ratios =
        meta_u32_vec(store, arch, &["attention.compress_ratios", "compress_ratios"]);
    let indexer_budget = meta_usize(
        store,
        arch,
        &[
            "indexer_budget",
            "attention.indexer_budget",
            "attention.indexer.budget",
            "attention.indexer.top_k",
            "indexer.budget",
            "attention.index_topk",
        ],
    )
    .unwrap_or(0);
    let indexer_compress_ratio = meta_usize(
        store,
        arch,
        &[
            "indexer_compress_ratio",
            "attention.indexer_compress_ratio",
            "attention.indexer.compress_ratio",
            "indexer.compress_ratio",
            "attention.indexer_kpool",
            "indexer.kpool",
        ],
    )
    .or_else(|| {
        is_qwen4
            .then(|| raw_compress_ratios.iter().copied().find(|&r| r > 0))
            .flatten()
    })
    .unwrap_or(0);
    let indexer_n_heads = meta_usize(
        store,
        arch,
        &[
            "indexer_n_heads",
            "attention.indexer_n_heads",
            "attention.indexer_head_count",
            "attention.indexer.head_count",
            "indexer.n_heads",
            "indexer.head_count",
        ],
    )
    .unwrap_or(0);
    let indexer_kv_heads = meta_usize(
        store,
        arch,
        &[
            "indexer_kv_heads",
            "attention.indexer_kv_heads",
            "attention.indexer_head_count_kv",
            "attention.indexer.head_count_kv",
            "indexer.kv_heads",
        ],
    )
    .unwrap_or(0);
    let indexer_head_dim = meta_usize(
        store,
        arch,
        &[
            "indexer_head_dim",
            "attention.indexer_head_dim",
            "attention.indexer_head_size",
            "attention.indexer_key_length",
            "attention.indexer.key_length",
            "attention.indexer.head_dim",
            "indexer.head_dim",
            "indexer.head_size",
        ],
    )
    .unwrap_or(0);

    // 2. MLA + DSA/CSA
    let kv_lora_rank =
        meta_usize(store, arch, &["attention.kv_lora_rank", "kv_lora_rank"]).unwrap_or(0);
    let q_lora_rank =
        meta_usize(store, arch, &["attention.q_lora_rank", "q_lora_rank"]).unwrap_or(0);
    let qk_rope_head_dim = meta_usize(
        store,
        arch,
        &["attention.qk_rope_head_dim", "qk_rope_head_dim"],
    )
    .or_else(|| {
        (kv_lora_rank > 0)
            .then(|| meta_usize(store, arch, &["rope.dimension_count"]))
            .flatten()
    })
    .unwrap_or(0);
    let qk_nope_head_dim = meta_usize(
        store,
        arch,
        &["attention.qk_nope_head_dim", "qk_nope_head_dim"],
    )
    .or_else(|| {
        if kv_lora_rank > 0 {
            key_len.and_then(|kl| kl.checked_sub(qk_rope_head_dim)).filter(|&d| d > 0)
        } else {
            None
        }
    })
    .unwrap_or(0);
    let v_head_dim = meta_usize(store, arch, &["attention.v_head_dim", "v_head_dim"])
        .or_else(|| {
            (kv_lora_rank > 0)
                .then(|| meta_usize(store, arch, &["attention.value_length"]))
                .flatten()
        })
        .unwrap_or(0);
    let o_lora_rank =
        meta_usize(store, arch, &["attention.o_lora_rank", "o_lora_rank"]).unwrap_or(0);
    let index_n_heads =
        meta_usize(store, arch, &["attention.index_n_heads", "index_n_heads"]).unwrap_or(0);
    let index_head_dim =
        meta_usize(store, arch, &["attention.index_head_dim", "index_head_dim"]).unwrap_or(0);
    let index_topk =
        meta_usize(store, arch, &["attention.index_topk", "index_topk"]).unwrap_or(0);
    let compress_ratios = if is_qwen4 && kv_lora_rank == 0 {
        Vec::new()
    } else {
        raw_compress_ratios
    };

    // 3. mHC + Engram + DSpark
    let mhc_streams = meta_usize(store, arch, &["mhc_streams", "mhc.streams"]).unwrap_or(0);
    let mhc_sinkhorn_iters =
        meta_usize(store, arch, &["mhc_sinkhorn_iters", "mhc.sinkhorn_iters"]).unwrap_or(0);
    let engram_layer_ids = meta_u32_vec(store, arch, &["engram_layer_ids", "engram.layer_ids"]);
    let engram_ngram_size =
        meta_usize(store, arch, &["engram_ngram_size", "engram.ngram_size"]).unwrap_or(0);
    let engram_table_dim =
        meta_usize(store, arch, &["engram_table_dim", "engram.table_dim"]).unwrap_or(0);
    let dspark_block_size =
        meta_usize(store, arch, &["dspark_block_size", "dspark.block_size"]).unwrap_or(0);

    // 4. Mamba-2 SSM
    let hybrid_override_pattern = meta_str(
        store,
        arch,
        &["hybrid_override_pattern", "ssm.hybrid_override_pattern"],
    );
    let is_gdn = is_qwen35 || is_qwen4;
    let (
        ssm_state_size,
        ssm_num_heads,
        ssm_head_dim,
        ssm_ngroups,
        ssm_conv_kernel,
        ssm_expand,
    ) = if is_gdn {
        (0, 0, 0, 0, 0, 0)
    } else {
        let ssm_inner = meta_usize(store, arch, &["ssm.inner_size"]).unwrap_or(0);
        let state = meta_usize(store, arch, &["ssm.state_size", "ssm_state_size"]).unwrap_or(0);
        let n_heads = meta_usize(
            store,
            arch,
            &["ssm.time_step_rank", "ssm.num_heads", "ssm_num_heads"],
        )
        .unwrap_or(0);
        let h_dim = meta_usize(store, arch, &["ssm.head_dim", "ssm_head_dim"])
            .or_else(|| ssm_inner.checked_div(n_heads).filter(|&v| v > 0))
            .unwrap_or(0);
        let ngroups =
            meta_usize(store, arch, &["ssm.group_count", "ssm.ngroups", "ssm_ngroups"]).unwrap_or(0);
        let conv = meta_usize(store, arch, &["ssm.conv_kernel", "ssm_conv_kernel"]).unwrap_or(0);
        let expand = meta_usize(store, arch, &["ssm.expand", "ssm_expand"])
            .or_else(|| ssm_inner.checked_div(hidden_size).filter(|&v| v > 0))
            .unwrap_or(0);
        (state, n_heads, h_dim, ngroups, conv, expand)
    };

    // 5. NoPE / iRoPE + Attention Sink
    let no_rope_layers = meta_no_rope_layers(store, arch, num_layers);
    let attn_temperature_tuning = meta_bool(
        store,
        arch,
        &["attention.temperature_tuning", "attn_temperature_tuning"],
    )
    .unwrap_or(false);
    let attn_scale_floor = meta_f32(
        store,
        arch,
        &[
            "attention.scale_floor",
            "attention.floor_scale",
            "attn_scale_floor",
            "floor_scale",
        ],
    )
    .unwrap_or(if attn_temperature_tuning { 8192.0 } else { 0.0 });
    let attn_scale = meta_f32(store, arch, &["attention.scale", "attn_scale"])
        .unwrap_or(if attn_temperature_tuning { 0.1 } else { 0.0 });
    let has_attention_sinks = meta_bool(
        store,
        arch,
        &["attention.sinks", "attention.has_sinks", "has_attention_sinks"],
    )
    .unwrap_or_else(|| {
        meta_usize(store, arch, &["attention.sink_size", "attention.num_sinks"]).is_some()
            || store
                .tensors
                .keys()
                .any(|k| k.ends_with(".attn_sinks.weight") || k.ends_with(".attn_sinks"))
            || lower == "gpt-oss"
            || lower == "gpt_oss"
    });

    // 6. ModernBERT
    let is_modernbert = lower.contains("modernbert");
    let local_attention = meta_usize(
        store,
        arch,
        &[
            "attention.local_attention",
            "local_attention",
            "attention.sliding_window",
        ],
    )
    .or_else(|| is_modernbert.then_some(128));
    let global_attn_every_n_layers = meta_usize(
        store,
        arch,
        &[
            "attention.global_attn_every_n_layers",
            "global_attn_every_n_layers",
        ],
    )
    .unwrap_or(if is_modernbert { 3 } else { 0 });
    let local_rope_theta = meta_f32(
        store,
        arch,
        &[
            "rope.freq_base_local",
            "rope.local_rope_theta",
            "local_rope_theta",
            "rope.freq_base_swa",
        ],
    )
    .or_else(|| is_modernbert.then_some(10_000.0));
    let global_rope_theta = meta_f32(
        store,
        arch,
        &[
            "rope.freq_base_global",
            "rope.global_rope_theta",
            "global_rope_theta",
            "rope.freq_base",
        ],
    )
    .or_else(|| is_modernbert.then_some(160_000.0));

    GgufFrontierConfig {
        hc_count,
        hc_lowrank,
        ple_layer_ids,
        ple_embed_dim,
        ple_conv_kernel_size,
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by,
        split_ngram_parts,
        indexer_budget,
        indexer_compress_ratio,
        indexer_n_heads,
        indexer_kv_heads,
        indexer_head_dim,
        kv_lora_rank,
        q_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        o_lora_rank,
        index_n_heads,
        index_head_dim,
        index_topk,
        compress_ratios,
        mhc_streams,
        mhc_sinkhorn_iters,
        engram_layer_ids,
        engram_ngram_size,
        engram_table_dim,
        dspark_block_size,
        hybrid_override_pattern,
        ssm_state_size,
        ssm_num_heads,
        ssm_head_dim,
        ssm_ngroups,
        ssm_conv_kernel,
        ssm_expand,
        no_rope_layers,
        attn_temperature_tuning,
        attn_scale_floor,
        attn_scale,
        has_attention_sinks,
        is_modernbert,
        local_attention,
        global_attn_every_n_layers,
        local_rope_theta,
        global_rope_theta,
    }
}
