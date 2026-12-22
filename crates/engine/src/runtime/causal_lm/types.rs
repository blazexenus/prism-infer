//! Internal layer, scratchpad, and public request/output types for [`super::CausalLmModel`].

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use prism_hal::{GgmlQuantKind, HalDevice};
use prism_protocol::{EngineSubmitEnvelope, QuantizationMode};

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::gguf::{GgmlRawView, GgufStore};
use crate::loader::safetensors::SafeTensorRowReader;
use crate::scheduler::expert_cache::ExpertKey;
use crate::scheduler::expert_cache::tiered::{CachedGgufExpert, GgufExpertDiskEntry, TieredExpertPool};
use crate::runtime::linear::LinearLayer;
use crate::runtime::mamba2::Mamba2Layer;
use crate::runtime::mla::loader::MlaLayer;
use crate::runtime::tokenizer::{ChatMessageInput, HfTokenizer};
use crate::runtime::vision::MediaAttachment;
use crate::runtime::vision_encoder::MultimodalRegistry;

use llguidance::toktrie::TokEnv;

use super::frontier_wiring::FrontierRuntimeState;
use super::qwen4::{Qwen4ModelState, Qwen4PleState, Qwen4QsaIndexer};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

/// Extended per-request sampling controls kept separate from [`SamplingParams`]
/// to preserve struct-literal compatibility across the workspace.
#[derive(Debug, Clone, Default)]
pub struct SamplingExtensions {
    pub presence_penalty: f32,
    pub logit_bias: HashMap<u32, f32>,
    pub logprobs: bool,
    pub top_logprobs: u8,
    pub thinking_budget: Option<u32>,
}

/// A single candidate token entry inside [`TokenLogprob::top_logprobs`].
#[derive(Debug, Clone, PartialEq)]
pub struct TopLogprobEntry {
    pub token_id: u32,
    pub logprob: f32,
}

/// Log-probability record for a sampled token and its top-k alternatives.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprobEntry>,
}

#[derive(Debug, Clone)]
pub struct GenerateChatRequest<'a> {
    pub messages: &'a [ChatMessageInput],
    pub media: &'a [MediaAttachment],
    pub params: &'a SamplingParams,
    pub envelope: &'a EngineSubmitEnvelope,
    pub cancel: &'a Arc<AtomicBool>,
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub radix_hit_tokens: usize,
    pub disk_write_bytes: u64,
}

pub(super) struct DenseMlp {
    pub(super) gate_proj: LinearLayer,
    pub(super) up_proj: LinearLayer,
    pub(super) down_proj: LinearLayer,
}

pub(super) struct FusedExpertMlp {
    pub(super) gate_up_proj: LinearLayer,
    pub(super) down_proj: LinearLayer,
}

pub(super) struct NvmePagedMoeMeta {
    pub(super) layer_idx: u16,
    pub(super) num_experts: usize,
    pub(super) inter_dim: usize,
    pub(super) in_dim: usize,
    pub(super) out_dim: usize,
    pub(super) sample_bytes: u64,
    pub(super) split_gate_up: bool,
    pub(super) gate_kind: GgmlQuantKind,
    pub(super) up_kind: Option<GgmlQuantKind>,
    pub(super) down_kind: GgmlQuantKind,
    pub(super) interleaved_gate_up: bool,
    pub(super) gate_bias: Option<Vec<f32>>,
    pub(super) up_bias: Option<Vec<f32>>,
    pub(super) down_bias: Option<Vec<f32>>,
}

pub(super) struct GgufExpertMmapMeta {
    pub(super) gate_tensor: String,
    pub(super) up_tensor: Option<String>,
    pub(super) down_tensor: String,
    pub(super) entry: GgufExpertDiskEntry,
}

pub(super) struct NvmeMmapFallback {
    pub(super) gguf: Arc<GgufStore>,
    pub(super) entries: HashMap<ExpertKey, GgufExpertMmapMeta>,
}

pub(super) struct NvmeExpertPager {
    pub(super) pool: Mutex<TieredExpertPool>,
    pub(super) mmap_fallback: Option<NvmeMmapFallback>,
    pub(super) ram_budget_bytes: usize,
}

impl NvmeExpertPager {
    pub(super) fn resolve_layer_experts(
        &self,
        layer_idx: u16,
        expert_ids: &[u16],
    ) -> Result<Vec<CachedGgufExpert>, InferError> {
        let mut pool = self.pool.lock().map_err(|_| {
            InferError::InvalidRequest("nvme expert pool lock poisoned".to_owned())
        })?;

        if let Some(fallback) = &self.mmap_fallback {
            let mut out = Vec::with_capacity(expert_ids.len());
            for &eid in expert_ids {
                let key = ExpertKey {
                    layer_idx,
                    expert_id: eid,
                };
                if let Some(hit) = pool.get_cached_gguf_expert(key) {
                    out.push(hit);
                    continue;
                }
                let meta = fallback.entries.get(&key).ok_or_else(|| {
                    InferError::InvalidArtifact(format!(
                        "missing mmap fallback GGUF expert ({layer_idx}, {eid})"
                    ))
                })?;
                let gate_view = fallback
                    .gguf
                    .raw_3d_expert_view(&meta.gate_tensor, usize::from(eid))
                    .ok_or_else(|| {
                        InferError::InvalidArtifact(format!(
                            "missing GGUF 3D view '{}' for expert {eid}",
                            meta.gate_tensor
                        ))
                    })?;
                let up_view = match &meta.up_tensor {
                    Some(up_t) => Some(
                        fallback
                            .gguf
                            .raw_3d_expert_view(up_t, usize::from(eid))
                            .ok_or_else(|| {
                                InferError::InvalidArtifact(format!(
                                    "missing GGUF 3D view '{up_t}' for expert {eid}"
                                ))
                            })?,
                    ),
                    None => None,
                };
                let down_view = fallback
                    .gguf
                    .raw_3d_expert_view(&meta.down_tensor, usize::from(eid))
                    .ok_or_else(|| {
                        InferError::InvalidArtifact(format!(
                            "missing GGUF 3D view '{}' for expert {eid}",
                            meta.down_tensor
                        ))
                    })?;
                let up_bytes = up_view.as_ref().map_or(&[][..], |v| v.as_bytes());
                let cached = pool.insert_gguf_expert_cached(
                    key,
                    &meta.entry,
                    gate_view.as_bytes(),
                    up_bytes,
                    down_view.as_bytes(),
                )?;
                fallback.gguf.advise_dontneed_tensor(&meta.gate_tensor);
                if let Some(up_t) = &meta.up_tensor {
                    fallback.gguf.advise_dontneed_tensor(up_t);
                }
                fallback.gguf.advise_dontneed_tensor(&meta.down_tensor);
                out.push(cached);
            }
            return Ok(out);
        }

        let resolved = pool.resolve_gguf_experts_step(layer_idx, expert_ids)?;
        drop(pool);
        resolved
            .into_iter()
            .zip(expert_ids.iter())
            .map(|(opt, &eid)| {
                opt.ok_or_else(|| {
                    InferError::InvalidArtifact(format!(
                        "failed to resolve Direct-IO GGUF expert ({layer_idx}, {eid})"
                    ))
                })
            })
            .collect()
    }
}

pub(super) struct SparseMoeMlp {
    pub(super) router: LinearLayer,
    pub(super) e_score_correction_bias: Option<Vec<f32>>,
    pub(super) experts: Vec<DenseMlp>,
    pub(super) nvme_paged: Option<NvmePagedMoeMeta>,
    pub(super) shared_expert: Option<DenseMlp>,
    pub(super) shared_expert_gate: Option<LinearLayer>,
    pub(super) top_k: usize,
    pub(super) norm_topk_prob: bool,
}

pub(super) struct FusedSparseMoeMlp {
    pub(super) router: LinearLayer,
    pub(super) e_score_correction_bias: Option<Vec<f32>>,
    pub(super) experts: Vec<FusedExpertMlp>,
    pub(super) nvme_paged: Option<NvmePagedMoeMeta>,
    pub(super) shared_expert: Option<DenseMlp>,
    pub(super) shared_expert_gate: Option<LinearLayer>,
    pub(super) top_k: usize,
    pub(super) norm_topk_prob: bool,
}

pub(super) struct Gemma4ParallelMoeMlp {
    pub(super) dense: DenseMlp,
    pub(super) post_ff_norm_1: Vec<f32>,
    pub(super) pre_ff_norm_2: Vec<f32>,
    pub(super) post_ff_norm_2: Vec<f32>,
    pub(super) router_proj: LinearLayer,
    pub(super) router_scale: Vec<f32>,
    pub(super) per_expert_scale: Vec<f32>,
    pub(super) experts: Vec<FusedExpertMlp>,
    pub(super) top_k: usize,
}

pub(super) struct Gemma4PleModel {
    pub(super) embed_tokens_per_layer: SafeTensorRowReader,
    pub(super) per_layer_model_projection: LinearLayer,
    pub(super) per_layer_projection_norm: Vec<f32>,
    pub(super) ple_dim: usize,
}

impl Gemma4PleModel {
    #[inline]
    pub(super) fn embed_scale(&self) -> f32 {
        (self.ple_dim as f32).sqrt()
    }
}

pub(super) struct Gemma4PleLayer {
    pub(super) per_layer_input_gate: LinearLayer,
    pub(super) per_layer_projection: LinearLayer,
    pub(super) post_per_layer_input_norm: Vec<f32>,
}

pub(super) enum MlpBlock {
    Dense(DenseMlp),
    SparseMoe(SparseMoeMlp),
    FusedSparseMoe(FusedSparseMoeMlp),
    Gemma4ParallelMoe(Gemma4ParallelMoeMlp),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GdnDims {
    pub(super) conv_kernel: usize,
    pub(super) num_k_heads: usize,
    pub(super) k_head_dim: usize,
    pub(super) num_v_heads: usize,
    pub(super) v_head_dim: usize,
}

impl GdnDims {
    pub(super) const fn key_dim(self) -> usize {
        self.num_k_heads * self.k_head_dim
    }

    pub(super) const fn val_dim(self) -> usize {
        self.num_v_heads * self.v_head_dim
    }

    pub(super) const fn conv_dim(self) -> usize {
        2 * self.key_dim() + self.val_dim()
    }
}

pub(super) struct FullAttnLayer {
    pub(super) num_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rotary_dim: usize,
    pub(super) rope_theta: f32,
    pub(super) rope_scale: f32,
    pub(super) is_sliding: bool,
    pub(super) sliding_window: Option<usize>,
    pub(super) attn_output_gate: bool,
    pub(super) is_nope: bool,
    pub(super) attn_sinks: Option<Vec<f32>>,
    pub(super) qsa_indexer: Option<Box<Qwen4QsaIndexer>>,
    pub(super) kv_source_layer: Option<usize>,
    pub(super) q_proj: LinearLayer,
    pub(super) k_proj: Option<LinearLayer>,
    pub(super) v_proj: Option<LinearLayer>,
    pub(super) o_proj: LinearLayer,
    pub(super) q_norm: Option<Vec<f32>>,
    pub(super) k_norm: Option<Vec<f32>>,
}

pub(super) struct GdnLayer {
    pub(super) slot: usize,
    pub(super) dims: GdnDims,
    pub(super) in_proj_qkv: LinearLayer,
    pub(super) in_proj_z: LinearLayer,
    pub(super) in_proj_a: LinearLayer,
    pub(super) in_proj_b: LinearLayer,
    pub(super) out_proj: LinearLayer,
    pub(super) conv1d_weight: Vec<f32>,
    pub(super) a_log: Vec<f32>,
    pub(super) dt_bias: Vec<f32>,
    pub(super) norm_weight: Vec<f32>,
}

pub(super) enum LayerAttention {
    FullAttn(FullAttnLayer),
    LinearGdn(GdnLayer),
    Mla(Box<MlaLayer>),
    Mamba2(Box<Mamba2Layer>),
}

pub(super) struct CausalLayer {
    pub(super) input_norm: Vec<f32>,
    pub(super) attn: LayerAttention,
    pub(super) post_attn_norm: Vec<f32>,
    pub(super) attn_post_norm: Option<Vec<f32>>,
    pub(super) mlp_post_norm: Option<Vec<f32>>,
    pub(super) gemma4_ple: Option<Gemma4PleLayer>,
    pub(super) layer_scalar: f32,
    pub(super) skip_mlp: bool,
    pub(super) mlp: MlpBlock,
}

impl CausalLayer {
    pub(super) fn for_each_linear(&self, mut f: impl FnMut(&LinearLayer)) {
        match &self.attn {
            LayerAttention::FullAttn(a) => {
                f(&a.q_proj);
                if let Some(k) = a.k_proj.as_ref() {
                    f(k);
                }
                if let Some(v) = a.v_proj.as_ref() {
                    f(v);
                }
                f(&a.o_proj);
                if let Some(qsa) = a.qsa_indexer.as_deref() {
                    qsa.for_each_linear(&mut f);
                }
            }
            LayerAttention::LinearGdn(g) => {
                f(&g.in_proj_qkv);
                f(&g.in_proj_z);
                f(&g.in_proj_a);
                f(&g.in_proj_b);
                f(&g.out_proj);
            }
            LayerAttention::Mla(_) | LayerAttention::Mamba2(_) => {}
        }
        match &self.mlp {
            MlpBlock::Dense(d) => {
                f(&d.gate_proj);
                f(&d.up_proj);
                f(&d.down_proj);
            }
            MlpBlock::Gemma4ParallelMoe(moe) => {
                f(&moe.dense.gate_proj);
                f(&moe.dense.up_proj);
                f(&moe.dense.down_proj);
                f(&moe.router_proj);
                for exp in &moe.experts {
                    f(&exp.gate_up_proj);
                    f(&exp.down_proj);
                }
            }
            MlpBlock::FusedSparseMoe(moe) => {
                f(&moe.router);
                if let Some(sh) = moe.shared_expert.as_ref() {
                    f(&sh.gate_proj);
                    f(&sh.up_proj);
                    f(&sh.down_proj);
                }
                if let Some(sg) = moe.shared_expert_gate.as_ref() {
                    f(sg);
                }
                for exp in &moe.experts {
                    f(&exp.gate_up_proj);
                    f(&exp.down_proj);
                }
            }
            MlpBlock::SparseMoe(moe) => {
                f(&moe.router);
                if let Some(sh) = moe.shared_expert.as_ref() {
                    f(&sh.gate_proj);
                    f(&sh.up_proj);
                    f(&sh.down_proj);
                }
                if let Some(sg) = moe.shared_expert_gate.as_ref() {
                    f(sg);
                }
                for exp in &moe.experts {
                    f(&exp.gate_proj);
                    f(&exp.up_proj);
                    f(&exp.down_proj);
                }
            }
        }
        if let Some(ple) = self.gemma4_ple.as_ref() {
            f(&ple.per_layer_input_gate);
            f(&ple.per_layer_projection);
        }
    }

    pub(super) fn for_each_linear_mut(&mut self, mut f: impl FnMut(&mut LinearLayer)) {
        match &mut self.attn {
            LayerAttention::FullAttn(a) => {
                f(&mut a.q_proj);
                if let Some(k) = a.k_proj.as_mut() {
                    f(k);
                }
                if let Some(v) = a.v_proj.as_mut() {
                    f(v);
                }
                f(&mut a.o_proj);
                if let Some(qsa) = a.qsa_indexer.as_deref_mut() {
                    qsa.for_each_linear_mut(&mut f);
                }
            }
            LayerAttention::LinearGdn(g) => {
                f(&mut g.in_proj_qkv);
                f(&mut g.in_proj_z);
                f(&mut g.in_proj_a);
                f(&mut g.in_proj_b);
                f(&mut g.out_proj);
            }
            LayerAttention::Mla(_) | LayerAttention::Mamba2(_) => {}
        }
        match &mut self.mlp {
            MlpBlock::Dense(d) => {
                f(&mut d.gate_proj);
                f(&mut d.up_proj);
                f(&mut d.down_proj);
            }
            MlpBlock::Gemma4ParallelMoe(moe) => {
                f(&mut moe.dense.gate_proj);
                f(&mut moe.dense.up_proj);
                f(&mut moe.dense.down_proj);
                f(&mut moe.router_proj);
                for exp in &mut moe.experts {
                    f(&mut exp.gate_up_proj);
                    f(&mut exp.down_proj);
                }
            }
            MlpBlock::FusedSparseMoe(moe) => {
                f(&mut moe.router);
                if let Some(sh) = moe.shared_expert.as_mut() {
                    f(&mut sh.gate_proj);
                    f(&mut sh.up_proj);
                    f(&mut sh.down_proj);
                }
                if let Some(sg) = moe.shared_expert_gate.as_mut() {
                    f(sg);
                }
                for exp in &mut moe.experts {
                    f(&mut exp.gate_up_proj);
                    f(&mut exp.down_proj);
                }
            }
            MlpBlock::SparseMoe(moe) => {
                f(&mut moe.router);
                if let Some(sh) = moe.shared_expert.as_mut() {
                    f(&mut sh.gate_proj);
                    f(&mut sh.up_proj);
                    f(&mut sh.down_proj);
                }
                if let Some(sg) = moe.shared_expert_gate.as_mut() {
                    f(sg);
                }
                for exp in &mut moe.experts {
                    f(&mut exp.gate_proj);
                    f(&mut exp.up_proj);
                    f(&mut exp.down_proj);
                }
            }
        }
        if let Some(ple) = self.gemma4_ple.as_mut() {
            f(&mut ple.per_layer_input_gate);
            f(&mut ple.per_layer_projection);
        }
    }
}

/// Pre-allocated per-request decode scratchpad (zero runtime heap allocation in hot loop).
pub(super) struct DecodeScratch {
    pub(super) x: Vec<f32>,
    pub(super) norm_x: Vec<f32>,
    pub(super) q_raw: Vec<f32>,
    pub(super) q: Vec<f32>,
    pub(super) attn_gate: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
    pub(super) head_tmp: Vec<f32>,
    pub(super) attn_out: Vec<f32>,
    pub(super) o_buf: Vec<f32>,
    pub(super) gdn_qkv: Vec<f32>,
    pub(super) gdn_z: Vec<f32>,
    pub(super) gdn_a: Vec<f32>,
    pub(super) gdn_b: Vec<f32>,
    pub(super) gdn_q_norm: Vec<f32>,
    pub(super) gdn_k_norm: Vec<f32>,
    pub(super) gdn_out: Vec<f32>,
    pub(super) gdn_norm_tmp: Vec<f32>,
    pub(super) gate: Vec<f32>,
    pub(super) up: Vec<f32>,
    pub(super) gate_up: Vec<f32>,
    pub(super) act: Vec<f32>,
    pub(super) down: Vec<f32>,
    pub(super) router_logits: Vec<f32>,
    pub(super) router_probs: Vec<f32>,
    pub(super) moe_acc: Vec<f32>,
    pub(super) gemma4_ple_tok: Vec<f32>,
    pub(super) gemma4_ple_ctx: Vec<f32>,
    pub(super) gemma4_ple_gate: Vec<f32>,
    pub(super) hc_streams: Vec<f32>,
    pub(super) hc_normed: Vec<f32>,
    pub(super) hc_low: Vec<f32>,
    pub(super) hc_mix: Vec<f32>,
    pub(super) hc_inject: Vec<f32>,
    pub(super) qwen4_ple_states: Vec<Qwen4PleState>,
    pub(super) mrope_coords: Option<[i32; 3]>,
    pub(super) frontier_req_id: u64,
    pub(super) mhc_streams: Vec<f32>,
    pub(super) mhc_mixed: Vec<f32>,
    pub(super) mhc_residual: Vec<f32>,
}

impl DecodeScratch {
    pub(super) fn allocate(arch: &ModelArchConfig, layers: &[CausalLayer]) -> Self {
        let h = arch.hidden_size;
        let max_head_dim = layers
            .iter()
            .filter_map(|l| match &l.attn {
                LayerAttention::FullAttn(a) => Some(a.head_dim),
                LayerAttention::LinearGdn(_)
                | LayerAttention::Mla(_)
                | LayerAttention::Mamba2(_) => None,
            })
            .max()
            .unwrap_or(arch.head_dim)
            .max(1);
        let q_dim = arch.num_attention_heads * max_head_dim;
        let q_raw_dim = if arch.attn_output_gate { q_dim * 2 } else { q_dim };
        let kv_dim = arch.num_key_value_heads * max_head_dim;

        let mut max_conv_dim = 0usize;
        let mut max_val_dim = 0usize;
        let mut max_v_heads = 0usize;
        let mut max_k_hd = 0usize;
        let mut max_v_hd = 0usize;
        for l in layers {
            if let LayerAttention::LinearGdn(g) = &l.attn {
                max_conv_dim = max_conv_dim.max(g.dims.conv_dim());
                max_val_dim = max_val_dim.max(g.dims.val_dim());
                max_v_heads = max_v_heads.max(g.dims.num_v_heads);
                max_k_hd = max_k_hd.max(g.dims.k_head_dim);
                max_v_hd = max_v_hd.max(g.dims.v_head_dim);
            }
        }

        let mut max_inter = arch
            .intermediate_size
            .max(arch.moe_intermediate_size)
            .max(arch.shared_expert_intermediate_size);
        for l in layers {
            match &l.mlp {
                MlpBlock::Dense(d) => max_inter = max_inter.max(d.gate_proj.out_dim()),
                MlpBlock::SparseMoe(m) => {
                    if let Some(e) = m.experts.first() {
                        max_inter = max_inter.max(e.gate_proj.out_dim());
                    }
                    if let Some(paged) = &m.nvme_paged {
                        max_inter = max_inter.max(paged.inter_dim);
                    }
                    if let Some(s) = &m.shared_expert {
                        max_inter = max_inter.max(s.gate_proj.out_dim());
                    }
                }
                MlpBlock::FusedSparseMoe(m) => {
                    if let Some(e) = m.experts.first() {
                        max_inter = max_inter.max(e.gate_up_proj.out_dim() / 2);
                    }
                    if let Some(paged) = &m.nvme_paged {
                        max_inter = max_inter.max(paged.inter_dim);
                    }
                    if let Some(s) = &m.shared_expert {
                        max_inter = max_inter.max(s.gate_proj.out_dim());
                    }
                }
                MlpBlock::Gemma4ParallelMoe(m) => {
                    max_inter = max_inter.max(m.dense.gate_proj.out_dim());
                    if let Some(e) = m.experts.first() {
                        max_inter = max_inter.max(e.gate_up_proj.out_dim() / 2);
                    }
                }
            }
        }
        let mut num_experts = arch.num_experts.max(1);
        for l in layers {
            match &l.mlp {
                MlpBlock::SparseMoe(m) => {
                    num_experts = num_experts.max(m.experts.len());
                    if let Some(paged) = &m.nvme_paged {
                        num_experts = num_experts.max(paged.num_experts);
                    }
                }
                MlpBlock::FusedSparseMoe(m) => {
                    num_experts = num_experts.max(m.experts.len());
                    if let Some(paged) = &m.nvme_paged {
                        num_experts = num_experts.max(paged.num_experts);
                    }
                }
                MlpBlock::Dense(_) | MlpBlock::Gemma4ParallelMoe(_) => {}
            }
        }
        let ple_total = arch.num_hidden_layers * arch.hidden_size_per_layer_input;
        let hc_hidden = arch.hc_count * h;
        let mhc_hidden = arch.mhc_streams * h;
        Self {
            x: vec![0.0; h],
            norm_x: vec![0.0; h],
            q_raw: vec![0.0; q_raw_dim],
            q: vec![0.0; q_dim],
            attn_gate: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            head_tmp: vec![0.0; max_head_dim],
            attn_out: vec![0.0; q_dim],
            o_buf: vec![0.0; h],
            gdn_qkv: vec![0.0; max_conv_dim],
            gdn_z: vec![0.0; max_val_dim],
            gdn_a: vec![0.0; max_v_heads],
            gdn_b: vec![0.0; max_v_heads],
            gdn_q_norm: vec![0.0; max_k_hd],
            gdn_k_norm: vec![0.0; max_k_hd],
            gdn_out: vec![0.0; max_val_dim],
            gdn_norm_tmp: vec![0.0; max_v_hd],
            gate: vec![0.0; max_inter],
            up: vec![0.0; max_inter],
            gate_up: vec![0.0; max_inter * 2],
            act: vec![0.0; max_inter],
            down: vec![0.0; h],
            router_logits: vec![0.0; num_experts],
            router_probs: vec![0.0; num_experts],
            moe_acc: vec![0.0; h],
            gemma4_ple_tok: vec![0.0; ple_total],
            gemma4_ple_ctx: vec![0.0; ple_total],
            gemma4_ple_gate: vec![0.0; arch.hidden_size_per_layer_input],
            hc_streams: vec![0.0; hc_hidden],
            hc_normed: vec![0.0; hc_hidden],
            hc_low: vec![0.0; arch.hc_lowrank],
            hc_mix: vec![0.0; hc_hidden],
            hc_inject: vec![0.0; arch.hc_count],
            qwen4_ple_states: Vec::new(),
            mrope_coords: None,
            frontier_req_id: 0,
            mhc_streams: vec![0.0; mhc_hidden],
            mhc_mixed: vec![0.0; mhc_hidden],
            mhc_residual: vec![0.0; h],
        }
    }

    pub(super) fn secure_zero(&mut self, device: &HalDevice) {
        device.secure_zero_f32(&mut self.x);
        device.secure_zero_f32(&mut self.norm_x);
        device.secure_zero_f32(&mut self.q_raw);
        device.secure_zero_f32(&mut self.q);
        device.secure_zero_f32(&mut self.attn_gate);
        device.secure_zero_f32(&mut self.k);
        device.secure_zero_f32(&mut self.v);
        device.secure_zero_f32(&mut self.head_tmp);
        device.secure_zero_f32(&mut self.attn_out);
        device.secure_zero_f32(&mut self.o_buf);
        device.secure_zero_f32(&mut self.gdn_qkv);
        device.secure_zero_f32(&mut self.gdn_z);
        device.secure_zero_f32(&mut self.gdn_a);
        device.secure_zero_f32(&mut self.gdn_b);
        device.secure_zero_f32(&mut self.gdn_q_norm);
        device.secure_zero_f32(&mut self.gdn_k_norm);
        device.secure_zero_f32(&mut self.gdn_out);
        device.secure_zero_f32(&mut self.gdn_norm_tmp);
        device.secure_zero_f32(&mut self.gate);
        device.secure_zero_f32(&mut self.up);
        device.secure_zero_f32(&mut self.gate_up);
        device.secure_zero_f32(&mut self.act);
        device.secure_zero_f32(&mut self.down);
        device.secure_zero_f32(&mut self.router_logits);
        device.secure_zero_f32(&mut self.router_probs);
        device.secure_zero_f32(&mut self.moe_acc);
        device.secure_zero_f32(&mut self.gemma4_ple_tok);
        device.secure_zero_f32(&mut self.gemma4_ple_ctx);
        device.secure_zero_f32(&mut self.gemma4_ple_gate);
        device.secure_zero_f32(&mut self.hc_streams);
        device.secure_zero_f32(&mut self.hc_normed);
        device.secure_zero_f32(&mut self.hc_low);
        device.secure_zero_f32(&mut self.hc_mix);
        device.secure_zero_f32(&mut self.hc_inject);
        for st in &mut self.qwen4_ple_states {
            st.secure_zero(device);
        }
        device.secure_zero_f32(&mut self.mhc_streams);
        device.secure_zero_f32(&mut self.mhc_mixed);
        device.secure_zero_f32(&mut self.mhc_residual);
    }
}

pub(super) struct ModelInitParts {
    pub(super) model_id: String,
    pub(super) arch: ModelArchConfig,
    pub(super) tokenizer: HfTokenizer,
    pub(super) tok_env: TokEnv,
    pub(super) embed_tokens: Vec<f32>,
    pub(super) embed_ggml_view: Option<GgmlRawView>,
    pub(super) layers: Vec<CausalLayer>,
    pub(super) gdn_layer_count: usize,
    pub(super) final_norm: Vec<f32>,
    pub(super) lm_head: Option<LinearLayer>,
    pub(super) gemma4_ple: Option<Gemma4PleModel>,
    pub(super) qwen4: Option<Qwen4ModelState>,
    pub(super) frontier: FrontierRuntimeState,
    pub(super) multimodal: MultimodalRegistry,
    pub(super) nvme_pager: Option<Arc<NvmeExpertPager>>,
    pub(super) quant: QuantizationMode,
}

#[derive(Default)]
pub(super) struct LinearSlotCounters {
    pub(super) gdn: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct RopeLayerSpec {
    pub(super) head_dim: usize,
    pub(super) rotary_dim: usize,
    pub(super) theta: f32,
    pub(super) scale: f32,
    pub(super) is_sliding: bool,
}
