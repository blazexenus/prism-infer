//! L4 MLA + DSA/CSA Runtime Layer Wrapper and Unified SafeTensors/GGUF Store Loader.
//!
//! Supports DeepSeek-V2-Lite (`q_lora_rank == 0`), DeepSeek-V3/V4 (`q_lora_rank > 0`, optional
//! `o_lora_rank`, DSA Lightning Indexer), and GGUF mapped tensor names (e.g.
//! `DeepSeek-V2-Lite-Chat-Q4_K_M`).

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;

use super::dsa::{DsaIndexerCache, DsaIndexerConfig, DsaIndexerWeights, DsaSparseIndexer};
use super::store_helpers::{
    detect_layer_prefix, load_linear_candidates, opt_read_norm_candidates, read_first_f32,
    read_norm_candidates, try_load_linear_candidates,
};
use super::{
    MlaAttentionBlock, MlaConfig, MlaLatentCache, MlaOutputLora, MlaProjectionWeights,
    TreeVerifyMask,
};

struct LoadedQWeights {
    w_dq: Option<Vec<f32>>,
    q_a_layernorm: Option<Vec<f32>>,
    w_uq: Vec<f32>,
}

/// Runtime MLA layer holding the weight-absorbed [`MlaAttentionBlock`] and optional [`DsaSparseIndexer`].
#[derive(Debug)]
pub struct MlaLayer {
    layer_idx: usize,
    block: MlaAttentionBlock,
    indexer: Option<DsaSparseIndexer>,
    quant: QuantizationMode,
}

impl MlaLayer {
    pub fn new(
        layer_idx: usize,
        block: MlaAttentionBlock,
        indexer: Option<DsaSparseIndexer>,
        quant: QuantizationMode,
    ) -> Self {
        Self {
            layer_idx,
            block,
            indexer,
            quant,
        }
    }

    /// Loads an [`MlaLayer`] from a unified [`SafeTensorsStore`] (HF Safetensors, `.prism`, or GGUF).
    pub fn load_from_store(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        layer_idx: usize,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        let mla_cfg = MlaConfig::from_arch(arch)?;
        let prefix = detect_layer_prefix(store, arch, layer_idx)?;
        let attn = format!("{prefix}layers.{layer_idx}.self_attn");
        let unit_offset = arch.unit_offset_rmsnorm;

        let q = load_q_weights(store, &mla_cfg, &attn, unit_offset)?;
        let (_, w_dkv_kr) = read_first_f32(
            store,
            &[
                format!("{attn}.kv_a_proj_with_mqa.weight"),
                format!("blk.{layer_idx}.attn_kv_a_mqa.weight"),
            ],
            "kv_a_proj_with_mqa.weight",
        )?;
        let kv_a_layernorm = read_norm_candidates(
            store,
            &[
                format!("{attn}.kv_a_layernorm.weight"),
                format!("{attn}.kv_a_norm.weight"),
                format!("blk.{layer_idx}.attn_kv_a_norm.weight"),
            ],
            unit_offset,
            "kv_a_layernorm.weight",
        )?;
        let w_ukv = load_kv_b_weights(store, &mla_cfg, &attn, layer_idx)?;
        let (w_o, o_lora) = load_o_weights(store, arch.o_lora_rank, &attn, layer_idx)?;

        let weights = MlaProjectionWeights {
            w_dq: q.w_dq,
            q_a_layernorm: q.q_a_layernorm,
            w_uq: q.w_uq,
            w_dkv_kr,
            kv_a_layernorm,
            w_ukv,
            w_o,
        };
        let attn_scale = if arch.attn_scale.is_finite() && arch.attn_scale > 0.0 {
            Some(arch.attn_scale)
        } else if arch
            .rope_type
            .as_deref()
            .is_some_and(|rt| rt.eq_ignore_ascii_case("yarn"))
        {
            let factor = f64::from(arch.rope_scaling_factor.unwrap_or(1.0));
            let m_all = arch
                .rope_mscale_all_dim
                .or(arch.rope_mscale)
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(f64::from);
            match m_all {
                Some(m) if factor > 1.0 => {
                    let yarn_m = 0.1 * m * factor.ln() + 1.0;
                    Some(((yarn_m * yarn_m) / (mla_cfg.qk_head_dim() as f64).sqrt()) as f32)
                }
                _ => None,
            }
        } else {
            None
        };
        let rope_inv_freqs = arch.rope_type.as_deref().and_then(|rt| {
            if rt.eq_ignore_ascii_case("default") || rt.is_empty() {
                None
            } else {
                let (freqs, _) = arch.compute_rope_inv_freqs(
                    mla_cfg.qk_rope_head_dim,
                    mla_cfg.qk_rope_head_dim,
                    None,
                    0,
                );
                Some(freqs)
            }
        });
        let block = MlaAttentionBlock::new_with_o_lora(mla_cfg, weights, o_lora)?
            .with_rope_interleaved(arch.rope_interleaved)
            .with_attn_scale(attn_scale)
            .with_rope_inv_freqs(rope_inv_freqs);

        let indexer = load_optional_indexer(store, device, arch, &prefix, layer_idx, quant)?;
        Ok(Self::new(layer_idx, block, indexer, quant))
    }

    pub const fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    pub const fn block(&self) -> &MlaAttentionBlock {
        &self.block
    }

    pub const fn indexer(&self) -> Option<&DsaSparseIndexer> {
        self.indexer.as_ref()
    }

    pub const fn quant(&self) -> QuantizationMode {
        self.quant
    }

    /// Runs a single autoregressive decode step, applying DSA/CSA sparse top-k selection when enabled.
    pub fn forward_decode_step(
        &self,
        device: &HalDevice,
        hidden: &[f32],
        cache: &mut MlaLatentCache,
        idx_cache: Option<&mut DsaIndexerCache>,
    ) -> Result<Vec<f32>, InferError> {
        let pos = cache.seq_len();
        let (c_kv, k_rope) = self.block.compress_kv(device, hidden, pos)?;
        cache.append_token(&c_kv, &k_rope)?;
        let pq = self.block.project_q_with_latent(device, hidden, pos)?;

        match (&self.indexer, idx_cache) {
            (Some(indexer), Some(ic)) => {
                let k_idx = indexer.project_key(device, hidden, pos)?;
                ic.append_key(&k_idx)?;
                if ic.seq_len() > indexer.config().index_topk {
                    let sel = indexer.select_topk(
                        device,
                        hidden,
                        pq.q_latent_norm.as_deref(),
                        pos,
                        ic,
                        ic.seq_len(),
                    )?;
                    self.block.attend_absorbed_at(
                        device,
                        &pq.q_nope,
                        &pq.q_rope,
                        cache,
                        Some(&sel.selected_tokens),
                    )
                } else {
                    self.block.attend_absorbed_at(device, &pq.q_nope, &pq.q_rope, cache, None)
                }
            }
            (Some(_), None) => Err(InferError::InvalidRequest(
                "MlaLayer with DSA indexer requires DsaIndexerCache".to_owned(),
            )),
            (None, _) => self.block.attend_absorbed_at(device, &pq.q_nope, &pq.q_rope, cache, None),
        }
    }

    /// Runs causal prefill over `hidden_seq` (`[seq_len, hidden_size]`), appending to `cache`.
    pub fn forward_prefill(
        &self,
        device: &HalDevice,
        hidden_seq: &[f32],
        seq_len: usize,
        cache: &mut MlaLatentCache,
        mut idx_cache: Option<&mut DsaIndexerCache>,
    ) -> Result<Vec<f32>, InferError> {
        let h_dim = self.block.config().hidden_size;
        if seq_len == 0 || hidden_seq.len() != seq_len * h_dim {
            return Err(InferError::InvalidRequest(
                "MLA prefill hidden_seq shape mismatch".to_owned(),
            ));
        }
        if self.indexer.is_some() && idx_cache.is_none() {
            return Err(InferError::InvalidRequest(
                "MlaLayer with DSA indexer requires DsaIndexerCache for prefill".to_owned(),
            ));
        }
        let mut out = Vec::with_capacity(seq_len * h_dim);
        for t in 0..seq_len {
            let hidden = &hidden_seq[t * h_dim..(t + 1) * h_dim];
            let step_out =
                self.forward_decode_step(device, hidden, cache, idx_cache.as_deref_mut())?;
            out.extend_from_slice(&step_out);
        }
        Ok(out)
    }

    /// Evaluates an EAGLE-3 speculative draft tree against committed `cache` using [`TreeVerifyMask`]
    /// (and [`DsaSparseIndexer::select_for_tree`] when DSA is enabled), then rolls `cache` back to `prefix_len`.
    pub fn forward_tree_verify(
        &self,
        device: &HalDevice,
        tree_hidden: &[f32],
        mask: &TreeVerifyMask,
        cache: &mut MlaLatentCache,
        idx_cache: Option<&DsaIndexerCache>,
    ) -> Result<Vec<f32>, InferError> {
        let tree_len = mask.tree_len();
        let h_dim = self.block.config().hidden_size;
        if tree_hidden.len() != tree_len * h_dim {
            return Err(InferError::InvalidRequest(
                "MLA tree verify hidden state length mismatch".to_owned(),
            ));
        }
        let prefix_len = cache.seq_len();
        let mut tree_q_latent = Vec::new();
        let mut tree_q_nope = Vec::with_capacity(tree_len);
        let mut tree_q_rope = Vec::with_capacity(tree_len);
        let mut tree_idx_keys = Vec::new();

        for (node_idx, &depth) in mask.depths().iter().enumerate() {
            let hidden = &tree_hidden[node_idx * h_dim..(node_idx + 1) * h_dim];
            let pos = prefix_len + depth;
            let (c_kv, k_rope) = self.block.compress_kv(device, hidden, pos)?;
            cache.append_token(&c_kv, &k_rope)?;
            let pq = self.block.project_q_with_latent(device, hidden, pos)?;
            if let Some(ql) = pq.q_latent_norm {
                tree_q_latent.extend_from_slice(&ql);
            }
            tree_q_nope.push(pq.q_nope);
            tree_q_rope.push(pq.q_rope);
            if let Some(ref indexer) = self.indexer {
                let k_idx = indexer.project_key(device, hidden, pos)?;
                tree_idx_keys.extend_from_slice(&k_idx);
            }
        }

        let tree_selections = match (&self.indexer, idx_cache) {
            (Some(indexer), Some(ic)) => Some(indexer.select_for_tree(
                device,
                tree_hidden,
                (!tree_q_latent.is_empty()).then_some(tree_q_latent.as_slice()),
                ic,
                &tree_idx_keys,
                mask,
            )?),
            (Some(_), None) => {
                cache.rollback_to(device, prefix_len)?;
                return Err(InferError::InvalidRequest(
                    "MlaLayer tree verify with DSA requires DsaIndexerCache".to_owned(),
                ));
            }
            (None, _) => None,
        };

        let mut out = Vec::with_capacity(tree_len * h_dim);
        for node_idx in 0..tree_len {
            let mut active: Vec<usize> = if let Some(ref selections) = tree_selections {
                let mut v = selections[node_idx].prefix_tokens.clone();
                v.extend(selections[node_idx].tree_ancestors.iter().map(|&a| prefix_len + a));
                v
            } else {
                let mut v: Vec<usize> = (0..prefix_len).collect();
                for cand in 0..tree_len {
                    if mask.is_ancestor(node_idx, cand) {
                        v.push(prefix_len + cand);
                    }
                }
                v
            };
            active.sort_unstable();
            active.dedup();
            let node_out = self.block.attend_absorbed_at(
                device,
                &tree_q_nope[node_idx],
                &tree_q_rope[node_idx],
                cache,
                Some(&active),
            )?;
            out.extend_from_slice(&node_out);
        }

        cache.rollback_to(device, prefix_len)?;
        Ok(out)
    }
}

fn load_q_weights(
    store: &SafeTensorsStore,
    cfg: &MlaConfig,
    attn: &str,
    unit_offset: bool,
) -> Result<LoadedQWeights, InferError> {
    if cfg.q_lora_rank.is_some() {
        let (_, w_dq) = read_first_f32(store, &[format!("{attn}.q_a_proj.weight")], "q_a_proj.weight")?;
        let q_a_norm = read_norm_candidates(
            store,
            &[format!("{attn}.q_a_layernorm.weight"), format!("{attn}.q_a_norm.weight")],
            unit_offset,
            "q_a_layernorm.weight",
        )?;
        let (_, w_uq) = read_first_f32(store, &[format!("{attn}.q_b_proj.weight")], "q_b_proj.weight")?;
        Ok(LoadedQWeights {
            w_dq: Some(w_dq),
            q_a_layernorm: Some(q_a_norm),
            w_uq,
        })
    } else {
        let (_, w_uq) = read_first_f32(store, &[format!("{attn}.q_proj.weight")], "q_proj.weight")?;
        Ok(LoadedQWeights {
            w_dq: None,
            q_a_layernorm: None,
            w_uq,
        })
    }
}

fn load_kv_b_weights(
    store: &SafeTensorsStore,
    cfg: &MlaConfig,
    attn: &str,
    layer_idx: usize,
) -> Result<Vec<f32>, InferError> {
    let fused_name = format!("{attn}.kv_b_proj.weight");
    if store.contains(&fused_name) {
        return Ok(store.read_f32(&fused_name)?.1);
    }
    let kb_name = format!("blk.{layer_idx}.attn_k_b.weight");
    let vb_name = format!("blk.{layer_idx}.attn_v_b.weight");
    if store.contains(&kb_name) && store.contains(&vb_name) {
        let (_, k_b) = store.read_f32(&kb_name)?;
        let (_, v_b) = store.read_f32(&vb_name)?;
        let k_stride = cfg.qk_nope_head_dim * cfg.kv_lora_rank;
        let v_stride = cfg.v_head_dim * cfg.kv_lora_rank;
        if k_b.len() != cfg.num_heads * k_stride || v_b.len() != cfg.num_heads * v_stride {
            return Err(InferError::InvalidArtifact(format!(
                "layer {layer_idx} split attn_k_b/attn_v_b dimension mismatch"
            )));
        }
        let mut merged = Vec::with_capacity(k_b.len() + v_b.len());
        for h in 0..cfg.num_heads {
            merged.extend_from_slice(&k_b[h * k_stride..(h + 1) * k_stride]);
            merged.extend_from_slice(&v_b[h * v_stride..(h + 1) * v_stride]);
        }
        return Ok(merged);
    }
    Err(InferError::InvalidArtifact(format!(
        "layer {layer_idx} missing '{fused_name}' (and split '{kb_name}'/'{vb_name}')"
    )))
}

fn load_o_weights(
    store: &SafeTensorsStore,
    o_lora_rank: usize,
    attn: &str,
    layer_idx: usize,
) -> Result<(Vec<f32>, Option<MlaOutputLora>), InferError> {
    if o_lora_rank > 0 {
        let (_, w_oa) = read_first_f32(
            store,
            &[
                format!("{attn}.o_a_proj.weight"),
                format!("{attn}.o_down_proj.weight"),
                format!("blk.{layer_idx}.attn_o_a.weight"),
            ],
            "o_a_proj.weight",
        )?;
        let (_, w_ob) = read_first_f32(
            store,
            &[
                format!("{attn}.o_b_proj.weight"),
                format!("{attn}.o_up_proj.weight"),
                format!("blk.{layer_idx}.attn_o_b.weight"),
            ],
            "o_b_proj.weight",
        )?;
        Ok((
            Vec::new(),
            Some(MlaOutputLora {
                rank: o_lora_rank,
                w_oa,
                w_ob,
            }),
        ))
    } else {
        let (_, w_o) = read_first_f32(store, &[format!("{attn}.o_proj.weight")], "o_proj.weight")?;
        Ok((w_o, None))
    }
}

fn load_optional_indexer(
    store: &SafeTensorsStore,
    device: &HalDevice,
    arch: &ModelArchConfig,
    prefix: &str,
    layer_idx: usize,
    quant: QuantizationMode,
) -> Result<Option<DsaSparseIndexer>, InferError> {
    let Some(idx_cfg) = DsaIndexerConfig::from_arch(arch)? else {
        return Ok(None);
    };
    let lp = format!("{prefix}layers.{layer_idx}");
    let wq_b = load_linear_candidates(
        store,
        device,
        &[
            format!("{lp}.self_attn.indexer.wq_b"),
            format!("{lp}.self_attn.indexer.q_proj"),
            format!("{lp}.indexer.wq_b"),
            format!("{lp}.indexer.q_proj"),
            format!("blk.{layer_idx}.indexer.wq_b"),
            format!("blk.{layer_idx}.indexer.q_proj"),
        ],
        quant,
        "indexer.wq_b",
    )?;
    let wk = load_linear_candidates(
        store,
        device,
        &[
            format!("{lp}.self_attn.indexer.wk"),
            format!("{lp}.self_attn.indexer.k_proj"),
            format!("{lp}.indexer.wk"),
            format!("{lp}.indexer.k_proj"),
            format!("blk.{layer_idx}.indexer.wk"),
            format!("blk.{layer_idx}.indexer.k_proj"),
        ],
        quant,
        "indexer.wk",
    )?;
    let weights_proj = try_load_linear_candidates(
        store,
        device,
        &[
            format!("{lp}.self_attn.indexer.weights_proj"),
            format!("{lp}.indexer.weights_proj"),
            format!("blk.{layer_idx}.indexer.weights_proj"),
        ],
        quant,
    )?;
    let q_norm = opt_read_norm_candidates(
        store,
        &[
            format!("{lp}.self_attn.indexer.q_norm.weight"),
            format!("{lp}.indexer.q_norm.weight"),
            format!("blk.{layer_idx}.indexer.q_norm.weight"),
        ],
        arch.unit_offset_rmsnorm,
    )?;
    let k_norm_weight = opt_read_norm_candidates(
        store,
        &[
            format!("{lp}.self_attn.indexer.k_norm.weight"),
            format!("{lp}.indexer.k_norm.weight"),
            format!("blk.{layer_idx}.indexer.k_norm.weight"),
        ],
        false,
    )?;
    let k_norm_bias = opt_read_norm_candidates(
        store,
        &[
            format!("{lp}.self_attn.indexer.k_norm.bias"),
            format!("{lp}.indexer.k_norm.bias"),
            format!("blk.{layer_idx}.indexer.k_norm.bias"),
        ],
        false,
    )?;

    Ok(Some(DsaSparseIndexer::new(
        idx_cfg,
        DsaIndexerWeights {
            wq_b,
            wk,
            weights_proj,
            q_norm,
            k_norm_weight,
            k_norm_bias,
        },
    )?))
}
