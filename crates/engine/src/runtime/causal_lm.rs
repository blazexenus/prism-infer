//! L4 Decoder-Only CausalLM Engine (Qwen3 / Qwen3.5 GDN Hybrid / Gemma 4 SWA / Qwen2 / Llama)
//! with GQA, Partial/Full RoPE, QK-Norm, SwiGLU/GeGLU, Softcapping, W4/W8 MetalCausalGraph,
//! `llguidance` constrained decoding (`<think>` two-phase delayed activation),
//! Qwen3-Embedding/Reranker, L3 Radix prefix caching, and `<1ms` cancellation.

mod decode;
mod frontier_wiring;
mod gdn;
mod generation;
pub use generation::PreparedChat;
mod grammar;
mod kv_prefix_pool;
mod loader;
mod metal_bridge;
mod multimodal;
mod ops;
mod prefill;
mod qwen4;
mod sampling;
pub mod spec_offload;
mod types;

#[cfg(test)]
mod kv_budget_tests;
#[cfg(test)]
mod regression_tests;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use llguidance::ParserFactory;
use llguidance::toktrie::TokEnv;
use prism_hal::metal_graph::MetalCausalGraph;
use prism_hal::{HalDevice, HalDeviceInfo, HalResidentBuffer};
use prism_protocol::{
    AccelBackend, HardwareConfig, KvCacheDtype, ModelSpec, PlacementTier, QuantizationMode,
};
use sha2::{Digest, Sha256};

use crate::error::InferError;
use crate::frontend::StructuredGrammarPlan;
use crate::loader::gguf::{GgmlRawView, GgufStore};
use crate::placement::config::ModelArchConfig;
use crate::placement::solver::{
    PlacementDecision, resolve_kv_layout_for_dtype, solve_placement,
};
use crate::scheduler::expert_cache::ExpertKey;
use crate::scheduler::expert_cache::tiered::TieredPoolStats;
use crate::scheduler::radix::RadixPrefixCache;
use crate::runtime::encoder::{
    build_qwen3_rerank_prompt, l2_normalize_slice, rerank_yes_no_probability,
};
use crate::runtime::linear::{LinearLayer, LinearStorage};
use crate::runtime::tokenizer::HfTokenizer;
use crate::runtime::vision_encoder::MultimodalRegistry;

use self::frontier_wiring::{
    FrontierRuntimeState, reconcile_frontier_placement_backend, uses_frontier_cpu_path_for_backend,
};
use self::generation::async_decode::MetalWave4Runtime;
use self::generation::batch_decode::BatchDecodeCoordinator;
use self::generation::interleave::MetalExecutionCoordinator;
use self::generation::metal_retrieval::{
    EmbedBatchCoordinator, RerankBatchCoordinator,
};
use self::grammar::build_tok_env;
use self::loader::{LoadModelPartsInput, load_model_parts};
use self::metal_bridge::{BuiltMetalGraph, MetalGraphBuildInputs, try_build_metal_graph};
use self::qwen4::Qwen4ModelState;
use self::types::{
    CausalLayer, Gemma4PleModel, LayerAttention, MlpBlock, ModelInitParts, NvmeExpertPager,
};

pub use self::generation::async_decode::{
    CaptureMetalGdnAnchorArgs, DEFAULT_METAL_GDN_ANCHOR_BUDGET_BYTES, EvictMetalSlotArgs,
    InsertMetalGdnAnchorArgs, MetalAsyncStepInput, MetalAsyncStepOutcome, MetalAsyncStepState,
    MetalGdnAnchor, MetalGdnAnchorCache, MetalSlotSwapPool, MetalSwapTier, RestoreMetalSlotArgs,
    SwappedMetalSlotMeta, evict_metal_slot_to_l2_l3, restore_metal_slot_from_l2_l3,
    run_metal_async_decode_step,
};
pub use self::generation::batch_decode::{BatchedDecodeStats, OwnedSampleParams};
pub use self::generation::interleave::{BatchRuntimeStats, StepPriority};
pub use self::generation::metal_retrieval::{EmbedBatchStats, RerankBatchStats};
pub use self::generation::varlen_batch::{
    VarlenBatchBackend, VarlenBatchCoordinator, VarlenBatchStats, VarlenStepOutcome,
    VarlenStepTicket, VarlenTicketKind,
};
pub use self::metal_bridge::Phase2RuntimeStatus;
pub use self::qwen4::{
    MtpDraftShadow, QsaIndexerShadow, QsaIndexerState, Qwen4MtpHead, Qwen4PleShadow,
    Qwen4PleState, Qwen4QsaIndexer,
};
pub use self::spec_offload::{
    BatchInvarianceReport, DeviceSamplingPlan, DraftDistribution, Eagle3TreeProposal,
    Eagle3TreeVerifyResult, ExpertUnionBatch, ExpertUnionTieredReport, HotSubsetDraftOutput,
    HotSubsetDraftParams, ShadowSlot, SpecDraftSource, SpecGenerationOutput, SpecOffloadConfig,
    SpecSession, SpecVerifyResult, SwaRingBackup, compute_sampling_distribution,
    deduplicate_expert_union, resolve_expert_union_tiered, rollback_to_pos,
    speculative_verify_and_sample, verify_eagle3_tree_on_model, verify_row_level_batch_invariance,
};
pub use self::types::{
    GenerateChatRequest, GenerationOutput, SamplingExtensions, SamplingParams, TokenLogprob,
    TopLogprobEntry,
};

#[derive(Debug, Clone, Default)]
pub struct GenerationConfigDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub max_new_tokens: Option<usize>,
}

impl GenerationConfigDefaults {
    fn from_model_dir(model_dir: &Path) -> Self {
        #[derive(serde::Deserialize)]
        struct RawGenCfg {
            temperature: Option<f32>,
            top_p: Option<f32>,
            top_k: Option<usize>,
            repetition_penalty: Option<f32>,
            max_new_tokens: Option<usize>,
        }
        let path = model_dir.join("generation_config.json");
        let Ok(raw_str) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(raw) = serde_json::from_str::<RawGenCfg>(&raw_str) else {
            return Self::default();
        };
        Self {
            temperature: raw.temperature.filter(|v| v.is_finite() && *v >= 0.0),
            top_p: raw.top_p.filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0),
            top_k: raw.top_k,
            repetition_penalty: raw.repetition_penalty.filter(|v| v.is_finite() && *v > 0.0),
            max_new_tokens: raw.max_new_tokens.filter(|&n| n > 0),
        }
    }
}

pub(super) struct ActiveDecodeGuard<'a> {
    counter: &'a AtomicUsize,
}

impl<'a> ActiveDecodeGuard<'a> {
    pub(super) fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self { counter }
    }
}

impl Drop for ActiveDecodeGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

use self::kv_prefix_pool::{
    GpuKvPrefixPool, GpuKvSlotEntry, MetalPrefixSnapshotSlots, compute_slot_prefix_match,
};

type StepBoundaryYieldHook = Arc<dyn Fn(u64) + Send + Sync>;

pub struct CausalLmModel {
    pub model_id: String,
    pub arch: ModelArchConfig,
    pub tokenizer: HfTokenizer,
    pub gen_defaults: GenerationConfigDefaults,
    device: HalDevice,
    embed_tokens: Vec<f32>,
    /// Zero-copy GGUF embedding row view retained only when `embed_tokens` was skipped on CPU
    /// and multimodal MRoPE needs occasional single-row lookups (`token_scaled_embed`).
    embed_ggml_row_source: Option<GgmlRawView>,
    embed_resident: Option<HalResidentBuffer>,
    layers: Vec<CausalLayer>,
    gdn_layer_count: usize,
    has_qsa_layers: bool,
    final_norm: Vec<f32>,
    lm_head: Option<LinearLayer>,
    /// Pre-extracted `(yes_id, no_id, yes_row, no_row)` rows (~8–24 KB) retained for tied-embedding
    /// reranker scoring after the full multi-GiB CPU `embed_tokens` table is freed post-GPU-upload.
    rerank_yes_no_tied: Option<(usize, usize, Vec<f32>, Vec<f32>)>,
    gemma4_ple: Option<Gemma4PleModel>,
    qwen4: Option<Qwen4ModelState>,
    frontier: FrontierRuntimeState,
    pub(super) multimodal: MultimodalRegistry,
    nvme_pager: Option<Arc<NvmeExpertPager>>,
    metal_graph: Option<MetalCausalGraph>,
    phase2_status: Phase2RuntimeStatus,
    max_context_len: usize,
    pub(super) gemm_crossover: usize,
    pub(super) prefill_us_per_tok: f64,
    decode_exec_plan: crate::runtime::exec_plan::ExecPlan,
    placement_decision: RwLock<PlacementDecision>,
    weight_fingerprint: String,
    draft_limit: usize,
    /// Guards GPU KV/GDN execution and tracks multi-slot `(cache_salt, resident_tokens)` for zero-copy LRU prefix reuse.
    metal_kv_prefix: Mutex<GpuKvPrefixPool>,
    /// Read-mostly shadow copy of `metal_kv_prefix` slots for lock-free admission prefix lookups.
    metal_prefix_snapshot: RwLock<MetalPrefixSnapshotSlots>,
    /// Wave 4 Metal GDN anchor checkpoint cache and L2/L3 KV slot swap manager.
    metal_wave4: Mutex<MetalWave4Runtime>,
    /// Multi-slot lease, step-level priority arbitration, and live continuous batch planner coordinator.
    step_coordinator: MetalExecutionCoordinator,
    /// Leader-Follower batched decode rendezvous for multi-slot `forward_batch_tokens`.
    batch_decode: BatchDecodeCoordinator,
    /// Unified token-budget mixed Prefill + Decode coordinator for Phase 2 `forward_varlen_batch`.
    varlen_batch: VarlenBatchCoordinator,
    /// Leader-Follower concurrent embedding micro-batcher for `prefill_last_hidden_batch`.
    embed_batch: EmbedBatchCoordinator,
    /// Leader-Follower concurrent rerank micro-batcher (`prefill_last_hidden_batch` / shared prefix).
    rerank_batch: RerankBatchCoordinator,
    tok_env: TokEnv,
    grammar_factory: OnceLock<Result<Arc<ParserFactory>, String>>,
    step_boundary_yield_hook: OnceLock<StepBoundaryYieldHook>,
    active_decode_seqs: AtomicUsize,
    observed_decode_tpot_us: AtomicU64,
}

impl CausalLmModel {
    pub fn load(
        device: &HalDevice,
        model_id: String,
        model_dir: &Path,
        prism_path: Option<&Path>,
        arch: ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        Self::load_with_quant(device, model_id, model_dir, prism_path, arch, quant)
    }

    pub fn load_with_quant(
        device: &HalDevice,
        model_id: String,
        model_dir: &Path,
        prism_path: Option<&Path>,
        arch: ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        Self::load_with_options(device, model_id, model_dir, prism_path, arch, quant, None)
    }

    pub fn load_with_options(
        device: &HalDevice,
        model_id: String,
        model_dir: &Path,
        prism_path: Option<&Path>,
        arch: ModelArchConfig,
        quant: QuantizationMode,
        requested_max_ctx: Option<usize>,
    ) -> Result<Self, InferError> {
        let fallback_spec = ModelSpec {
            id: model_id.clone(),
            aliases: Vec::new(),
            path: model_dir.to_string_lossy().into_owned(),
            task: Default::default(),
            quantization: quant,
            kv_cache_dtype: Default::default(),
            residency: Default::default(),
            max_context_len: requested_max_ctx
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0),
            sla_min_kv_tokens: requested_max_ctx
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0),
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        };
        let placement = solve_placement(device.info(), &HardwareConfig::default(), &fallback_spec, &arch);
        Self::load_inner(LoadCausalModelParams {
            device,
            model_id,
            model_dir,
            prism_path,
            arch,
            quant,
            spec: &fallback_spec,
            placement,
            requested_max_ctx,
        })
    }

    /// Loads the model driven by a complete L2 [`PlacementDecision`] and reconciles
    /// the stored decision against actual runtime graph/CPU fallback after initialization.
    pub fn load_with_placement(
        device: &HalDevice,
        model_dir: &Path,
        prism_path: Option<&Path>,
        arch: ModelArchConfig,
        spec: &ModelSpec,
        placement: PlacementDecision,
        requested_max_ctx: Option<usize>,
    ) -> Result<Self, InferError> {
        let quant = placement.resolved_quantization;
        Self::load_inner(LoadCausalModelParams {
            device,
            model_id: spec.id.clone(),
            model_dir,
            prism_path,
            arch,
            quant,
            spec,
            placement,
            requested_max_ctx,
        })
    }

    fn load_inner(params: LoadCausalModelParams<'_>) -> Result<Self, InferError> {
        let tokenizer = HfTokenizer::from_model_dir(params.model_dir)?;
        let gen_defaults = GenerationConfigDefaults::from_model_dir(params.model_dir);
        let tok_env = build_tok_env(params.model_dir, &params.arch, &tokenizer);
        let prism_fp = params
            .prism_path
            .and_then(|pp| crate::loader::prism_pack::PrismReader::open(pp).ok())
            .or_else(|| {
                let model_prism = params.model_dir.join("model.prism");
                model_prism
                    .is_file()
                    .then(|| crate::loader::prism_pack::PrismReader::open(&model_prism).ok())
                    .flatten()
            })
            .map(|r| r.weight_fingerprint().to_owned());
        let parts = load_model_parts(LoadModelPartsInput {
            device: params.device,
            model_id: params.model_id,
            model_dir: params.model_dir,
            prism_path: params.prism_path,
            arch: params.arch,
            tokenizer,
            tok_env,
            quant: params.quant,
            placement: &params.placement,
        })?;
        Self::finish_model_init(
            parts,
            ModelInitContext {
                device: params.device,
                gen_defaults,
                spec: params.spec,
                placement: params.placement,
                requested_max_ctx: params.requested_max_ctx,
                prism_fp: prism_fp.as_deref(),
                model_dir: params.model_dir,
                prism_path: params.prism_path,
            },
        )
    }

    /// A verification batch fits seven draft tokens and one target token.
    pub fn parse_draft_limit(value: &str) -> Result<usize, InferError> {
        match value.trim() {
            "auto" => Ok(3),
            s => match s.parse::<usize>() {
                Ok(v @ 0..=7) => Ok(v),
                _ => Err(InferError::InvalidRequest("mtp_steps must be auto or 0..7".to_owned())),
            },
        }
    }

    #[must_use]
    pub fn weight_fingerprint(&self) -> &str {
        &self.weight_fingerprint
    }

    /// Returns the number of sequences currently executing in the decode phase on this model.
    #[must_use]
    pub fn active_decode_seqs(&self) -> usize {
        self.active_decode_seqs.load(Ordering::Acquire)
    }

    /// Returns the EMA-smoothed observed decode TPOT in microseconds (`0` before first decode).
    #[must_use]
    pub fn observed_decode_tpot_us(&self) -> u64 {
        self.observed_decode_tpot_us.load(Ordering::Acquire)
    }

    pub(super) fn enter_decode_guard(&self) -> ActiveDecodeGuard<'_> {
        ActiveDecodeGuard::enter(&self.active_decode_seqs)
    }

    pub(super) fn record_observed_decode_tpot_us(&self, tpot_us: u64) {
        if tpot_us == 0 {
            return;
        }
        let mut cur = self.observed_decode_tpot_us.load(Ordering::Acquire);
        loop {
            let next = if cur == 0 {
                tpot_us
            } else {
                (cur.saturating_mul(3).saturating_add(tpot_us)) / 4
            };
            match self.observed_decode_tpot_us.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    #[must_use]
    pub fn effective_placement_decision(&self) -> PlacementDecision {
        match self.placement_decision.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    #[must_use]
    pub fn placement_tier(&self) -> PlacementTier {
        self.effective_placement_decision().tier
    }

    #[must_use]
    pub fn active_execution_backend(&self) -> AccelBackend {
        self.effective_placement_decision().active_execution_backend
    }

    #[must_use]
    pub fn actual_kv_bytes_per_elem(&self) -> u8 {
        self.effective_placement_decision().actual_kv_bytes_per_elem
    }

    pub fn calibrate_placement_with_telemetry(
        &self,
        cold_read_bytes: u64,
        hit_rate_ema: f64,
        observed_tpot_ms: f64,
    ) {
        if let Ok(mut guard) = self.placement_decision.write() {
            guard.calibrate_with_telemetry(cold_read_bytes, hit_rate_ema, observed_tpot_ms);
        }
    }

    pub fn effective_max_context_len(&self) -> usize {
        self.metal_graph
            .as_ref()
            .map_or(self.max_context_len, MetalCausalGraph::max_seq_len)
    }

    /// Returns the active [`MetalCausalGraph`] handle when Metal full-graph acceleration is enabled.
    #[must_use]
    pub fn metal_graph(&self) -> Option<&MetalCausalGraph> {
        self.metal_graph.as_ref()
    }

    /// Returns the maximum concurrent in-flight request capacity supported by this model instance.
    #[must_use]
    pub fn max_in_flight_requests(&self) -> usize {
        if self.metal_graph.is_some() {
            self.effective_batch_slots().max(1)
        } else {
            usize::MAX
        }
    }

    /// Returns the effective `B >= 1` batch slot count honoring Metal KV slots and concurrency caps.
    #[must_use]
    pub fn effective_batch_slots(&self) -> usize {
        const DEFAULT_CPU_BATCH_SLOTS: usize = 8;
        match &self.metal_graph {
            Some(graph) => {
                if self.phase2_status.paged_kv_enabled && self.phase2_status.max_paged_seqs > 0 {
                    (self.phase2_status.max_paged_seqs as usize).max(1)
                } else {
                    (graph.kv_slot_count() as usize).max(1)
                }
            }
            None => self.max_in_flight_requests().clamp(1, DEFAULT_CPU_BATCH_SLOTS),
        }
    }

    /// Returns reported Phase 2 Paged KV, Varlen batching, and Weight Repack status.
    #[must_use]
    pub const fn phase2_status(&self) -> Phase2RuntimeStatus {
        self.phase2_status
    }

    /// Returns cumulative mixed prefill+decode varlen batch coordinator counters.
    #[must_use]
    pub fn varlen_batch_stats(&self) -> VarlenBatchStats {
        self.varlen_batch.stats()
    }

    /// Returns live `GranulePagedKvAllocator` stats from the Metal execution coordinator.
    #[must_use]
    pub fn paged_kv_stats(&self) -> Option<crate::scheduler::kv_pool::PagedKvStats> {
        self.step_coordinator.paged_kv_stats()
    }

    /// Creates a `B >= 1` continuous batch planner configured from this model's slot count and prefill profile.
    pub fn continuous_batch_planner(&self) -> Result<crate::scheduler::ContinuousBatchPlanner, InferError> {
        self.continuous_batch_planner_for_batch(self.effective_batch_slots())
    }

    /// Creates a [`crate::scheduler::ContinuousBatchPlanner`] with an explicit `max_batch_size`.
    pub fn continuous_batch_planner_for_batch(
        &self,
        max_batch_size: usize,
    ) -> Result<crate::scheduler::ContinuousBatchPlanner, InferError> {
        let prefill_cfg = self.resolve_chunked_prefill_config();
        crate::scheduler::ContinuousBatchPlanner::new(crate::scheduler::ContinuousBatchConfig::new(
            max_batch_size,
            prefill_cfg,
        ))
    }

    /// Returns live multi-slot step interleaving and `ContinuousBatchPlanner` counters.
    #[must_use]
    pub fn batch_runtime_stats(&self) -> BatchRuntimeStats {
        self.step_coordinator.snapshot_stats()
    }

    /// Returns cumulative multi-slot batched decode execution counters
    /// (aggregating both legacy `forward_batch_tokens` and Phase 2 `forward_varlen_batch`).
    #[must_use]
    pub fn batched_decode_stats(&self) -> BatchedDecodeStats {
        let mut stats = self.batch_decode.stats();
        let varlen = self.varlen_batch.stats();
        if varlen.decode_tokens_total > 0 {
            stats.batched_steps_total = stats
                .batched_steps_total
                .saturating_add(varlen.varlen_steps_total);
            stats.batched_tokens_total = stats
                .batched_tokens_total
                .saturating_add(varlen.decode_tokens_total);
        }
        stats
    }

    /// Returns cumulative concurrent embedding micro-batch execution counters.
    #[must_use]
    pub fn embed_batch_stats(&self) -> EmbedBatchStats {
        self.embed_batch.stats()
    }

    pub fn rerank_batch_stats(&self) -> RerankBatchStats {
        self.rerank_batch.stats()
    }

    /// Synchronizes the read-mostly shadow prefix snapshot from the locked GPU prefix pool.
    pub(super) fn sync_metal_prefix_snapshot(&self, pool: &GpuKvPrefixPool) {
        let snapshot: MetalPrefixSnapshotSlots = pool
            .slots
            .iter()
            .map(|slot| slot.as_ref().map(|e| (e.cache_salt.clone(), e.tokens.clone())))
            .collect();
        let replaced = match self.metal_prefix_snapshot.write() {
            Ok(mut guard) => std::mem::replace(&mut *guard, snapshot),
            Err(poisoned) => std::mem::replace(&mut *poisoned.into_inner(), snapshot),
        };
        drop(replaced);
    }

    /// Computes the longest matching cached GPU prefix length from the shadow snapshot
    /// without acquiring `metal_kv_prefix`.
    #[must_use]
    pub fn lookup_metal_prefix_nonblocking(&self, cache_salt: &str, prompt_tokens: &[u32]) -> usize {
        if prompt_tokens.is_empty() {
            return 0;
        }
        let min_swa = self.min_sliding_window();
        let guard = match self.metal_prefix_snapshot.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .iter()
            .flatten()
            .map(|(salt, tokens)| {
                compute_slot_prefix_match(salt, tokens, cache_salt, prompt_tokens, min_swa, false)
            })
            .fold(0usize, usize::max)
    }

    #[must_use]
    pub fn has_native_mtp(&self) -> bool {
        self.qwen4
            .as_ref()
            .is_some_and(|q| q.mtp_head.as_ref().is_some_and(|m| m.hc_count() > 0))
    }

    #[must_use]
    pub fn exec_plan(&self) -> &crate::runtime::exec_plan::ExecPlan {
        &self.decode_exec_plan
    }

    #[must_use]
    pub fn compile_exec_plan(&self, batch_size: usize) -> crate::runtime::exec_plan::ExecPlan {
        crate::runtime::exec_plan::ExecPlan::compile_with_crossover(
            &self.arch,
            batch_size,
            self.has_native_mtp(),
            self.gemm_crossover,
        )
    }

    pub(super) fn token_scaled_embed(&self, token_id: u32, out: &mut [f32]) {
        let h = self.arch.hidden_size;
        let tid = (token_id as usize).min(self.arch.vocab_size.saturating_sub(1));
        if (tid + 1).saturating_mul(h) <= self.embed_tokens.len() {
            out[..h].copy_from_slice(&self.embed_tokens[tid * h..(tid + 1) * h]);
        } else if let Some(view) = self.embed_ggml_row_source.as_ref()
            && dequantize_ggml_view_row_into(view, tid, &mut out[..h])
        {
            // Dequantized single row directly into `out[..h]`.
        } else {
            out[..h].fill(0.0);
        }
        let scale = self.arch.embed_scale();
        if (scale - 1.0).abs() > 1e-6 {
            for v in &mut out[..h] {
                *v *= scale;
            }
        }
    }

    fn finish_model_init(
        mut parts: ModelInitParts,
        ctx: ModelInitContext<'_>,
    ) -> Result<Self, InferError> {
        let ModelInitContext {
            device,
            gen_defaults,
            spec,
            mut placement,
            requested_max_ctx,
            prism_fp,
            model_dir,
            prism_path,
        } = ctx;
        let draft_limit = Self::parse_draft_limit(&spec.mtp_steps)?;
        let weight_fingerprint = compute_weight_fingerprint(&parts, spec, prism_fp, model_dir, prism_path);

        let max_context_len = resolve_effective_max_context(
            device,
            &parts.arch,
            parts.quant,
            spec.kv_cache_dtype,
            requested_max_ctx,
        );
        let crossover_prof = device.profile_gemm_crossover();
        let gemm_crossover = usize::try_from(crossover_prof.m_cross).unwrap_or(8).max(2);
        let prefill_us_per_tok = if crossover_prof.prefill_us_per_tok.is_finite()
            && crossover_prof.prefill_us_per_tok > 0.0
        {
            crossover_prof.prefill_us_per_tok
        } else {
            250.0
        };
        let has_mtp = parts
            .qwen4
            .as_ref()
            .is_some_and(|q| q.mtp_head.as_ref().is_some_and(|m| m.hc_count() > 0));
        let decode_exec_plan = crate::runtime::exec_plan::ExecPlan::compile_with_crossover(
            &parts.arch,
            1,
            has_mtp,
            gemm_crossover,
        );
        let has_nvme_paged_layers = parts.layers.iter().any(|l| match &l.mlp {
            MlpBlock::FusedSparseMoe(m) => m.nvme_paged.is_some(),
            MlpBlock::SparseMoe(m) => m.nvme_paged.is_some(),
            MlpBlock::Dense(_) | MlpBlock::Gemma4ParallelMoe(_) => false,
        });
        if has_nvme_paged_layers
            && !matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Metal)
        {
            tracing::info!(
                model_id = %parts.model_id,
                backend = ?device.backend(),
                "GPU backend lacks external tiered MoE provider; routing nvme_paged MoE to CPU NvmeExpertPager"
            );
        }
        let skip_metal_graph = (has_nvme_paged_layers
            && !matches!(device.backend(), AccelBackend::Cuda | AccelBackend::Metal))
            || uses_frontier_cpu_path_for_backend(
                &parts.arch,
                &parts.layers,
                &parts.frontier,
                device.backend(),
            );
        let built_graph: Option<BuiltMetalGraph> = if skip_metal_graph {
            tracing::warn!(
                model_id = %parts.model_id,
                backend = ?device.backend(),
                has_nvme_paged_layers,
                "skip_metal_graph triggered before try_build_metal_graph; falling back to CPU"
            );
            None
        } else {
            try_build_metal_graph(MetalGraphBuildInputs {
                device,
                arch: &parts.arch,
                embed_tokens: &parts.embed_tokens,
                embed_ggml_view: parts.embed_ggml_view.as_ref(),
                final_norm: &parts.final_norm,
                lm_head: parts.lm_head.as_ref(),
                gemma4_ple: parts.gemma4_ple.as_ref(),
                qwen4: parts.qwen4.as_ref(),
                layers: &mut parts.layers,
                nvme_pager: parts.nvme_pager.as_ref(),
                quant: parts.quant,
                kv_cache_dtype: spec.kv_cache_dtype,
                max_seq_len: max_context_len,
            })
        };
        let (metal_graph, phase2_status) = match built_graph {
            Some(BuiltMetalGraph { graph, phase2 }) => (Some(graph), phase2),
            None => (None, Phase2RuntimeStatus::default()),
        };
        if metal_graph.is_none()
            && parts.embed_tokens.is_empty()
            && let Some(view) = parts.embed_ggml_view.as_ref()
        {
            parts.embed_tokens = dequantize_ggml_view_to_f32(view)?;
        }
        if metal_graph.is_none() {
            for layer in &mut parts.layers {
                layer.for_each_linear_mut(|lin| lin.register_resident_if_eligible(device));
            }
            if let Some(head) = parts.lm_head.as_mut() {
                head.register_resident_if_eligible(device);
            }
            if let Some(ple) = parts.gemma4_ple.as_mut() {
                ple.per_layer_model_projection
                    .register_resident_if_eligible(device);
            }
        }
        let has_qsa_layers = parts
            .layers
            .iter()
            .any(|l| matches!(&l.attn, LayerAttention::FullAttn(a) if a.qsa_indexer.is_some()));
        // Release duplicate CPU weights once MetalCausalGraph owns resident GPU buffers
        // (eliminates 2x UMA/host memory pressure on 27B–122B models and unmaps GGUF shards).
        let keep_cpu_embed = parts.multimodal.has_any()
            || parts.qwen4.as_ref().is_some_and(|q| q.mtp_head.is_some())
            || parts.frontier.dspark_drafter.is_some();
        let mut rerank_yes_no_tied = None;
        let mut embed_ggml_row_source = None;
        if metal_graph.is_some() {
            parts.layers.clear();
            if let Some(head) = parts.lm_head.as_mut() {
                head.release_resident();
            }
            if parts.lm_head.is_none() && (!keep_cpu_embed || parts.embed_tokens.is_empty()) {
                let h = parts.arch.hidden_size;
                let vocab = parts.arch.vocab_size;
                let lookup_id = |word: &str| -> Option<usize> {
                    parts
                        .tokenizer
                        .token_id(word)
                        .or_else(|| parts.tokenizer.encode(word, false).first().copied())
                        .map(|id| id as usize)
                        .filter(|&id| id < vocab)
                };
                if let (Some(yes_id), Some(no_id)) = (lookup_id("yes"), lookup_id("no")) {
                    if (yes_id + 1).saturating_mul(h) <= parts.embed_tokens.len()
                        && (no_id + 1).saturating_mul(h) <= parts.embed_tokens.len()
                    {
                        rerank_yes_no_tied = Some((
                            yes_id,
                            no_id,
                            parts.embed_tokens[yes_id * h..(yes_id + 1) * h].to_vec(),
                            parts.embed_tokens[no_id * h..(no_id + 1) * h].to_vec(),
                        ));
                    } else if let Some(view) = parts.embed_ggml_view.as_ref()
                        && let (Some(yes_row), Some(no_row)) = (
                            dequantize_ggml_view_row(view, yes_id),
                            dequantize_ggml_view_row(view, no_id),
                        )
                    {
                        rerank_yes_no_tied = Some((yes_id, no_id, yes_row, no_row));
                    }
                }
            }
            if keep_cpu_embed && parts.embed_tokens.is_empty() && parts.multimodal.has_any() {
                embed_ggml_row_source = parts.embed_ggml_view.take();
            }
            if !keep_cpu_embed {
                parts.embed_tokens.clear();
                parts.embed_tokens.shrink_to_fit();
                if parts.nvme_pager.is_some() {
                    // Drops GgmlRawView's Arc<ReadOnlyMmap> so large GGUF shards unmap cleanly.
                    parts.lm_head = None;
                }
            }
        }
        // Drop temporary zero-copy GGUF embedding view so it never stays resident unnecessarily.
        parts.embed_ggml_view = None;
        let embed_resident = if metal_graph.is_none()
            && parts.lm_head.is_none()
            && parts.embed_tokens.len() >= 8 * 1024 * 1024
        {
            device.register_f32_buffer(&parts.embed_tokens)
        } else {
            None
        };
        let actual_backend = if metal_graph.is_some() {
            device.backend()
        } else {
            AccelBackend::Cpu
        };
        placement.reconcile_with_runtime_backend(actual_backend, spec, &parts.arch);
        reconcile_frontier_placement_backend(
            &parts.arch,
            &parts.layers,
            Some(&parts.frontier),
            spec,
            &mut placement,
        );

        let kv_slots = metal_graph
            .as_ref()
            .map_or(1, |g| g.kv_slot_count() as usize);

        let prefix_slot_count = kv_slots.max(1);
        let num_layers = parts.arch.num_hidden_layers.max(1);
        let kv_dim = parts
            .arch
            .num_key_value_heads
            .saturating_mul(parts.arch.head_dim)
            .max(1);
        let coord_max_seqs = if phase2_status.paged_kv_enabled && phase2_status.max_paged_seqs > 0 {
            phase2_status.max_paged_seqs as usize
        } else {
            prefix_slot_count
        };

        Ok(Self {
            model_id: parts.model_id,
            arch: parts.arch,
            tokenizer: parts.tokenizer,
            gen_defaults,
            device: device.clone(),
            embed_tokens: parts.embed_tokens,
            embed_ggml_row_source,
            embed_resident,
            layers: parts.layers,
            gdn_layer_count: parts.gdn_layer_count,
            has_qsa_layers,
            final_norm: parts.final_norm,
            lm_head: parts.lm_head,
            rerank_yes_no_tied,
            gemma4_ple: parts.gemma4_ple,
            qwen4: parts.qwen4,
            frontier: parts.frontier,
            multimodal: parts.multimodal,
            nvme_pager: parts.nvme_pager,
            metal_graph,
            phase2_status,
            max_context_len,
            gemm_crossover,
            prefill_us_per_tok,
            decode_exec_plan,
            placement_decision: RwLock::new(placement),
            weight_fingerprint,
            draft_limit,
            metal_kv_prefix: Mutex::new(GpuKvPrefixPool::new(prefix_slot_count)),
            metal_prefix_snapshot: RwLock::new(vec![None; prefix_slot_count]),
            metal_wave4: Mutex::new(MetalWave4Runtime::new()),
            step_coordinator: MetalExecutionCoordinator::new_with_paged_kv(
                coord_max_seqs,
                num_layers,
                kv_dim,
                phase2_status.paged_kv_enabled,
                phase2_status.paged_kv_num_blocks as usize,
            ),
            batch_decode: BatchDecodeCoordinator::new(),
            varlen_batch: VarlenBatchCoordinator::new(
                phase2_status.paged_kv_enabled && phase2_status.varlen_batch_supported,
            ),
            embed_batch: EmbedBatchCoordinator::new(),
            rerank_batch: RerankBatchCoordinator::new(),
            tok_env: parts.tok_env,
            grammar_factory: OnceLock::new(),
            step_boundary_yield_hook: OnceLock::new(),
            active_decode_seqs: AtomicUsize::new(0),
            observed_decode_tpot_us: AtomicU64::new(0),
        })
    }

    pub fn generate_chat<F>(
        &self,
        _device: &HalDevice,
        radix: &RadixPrefixCache,
        req: &GenerateChatRequest<'_>,
        on_delta: F,
    ) -> Result<GenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        self.generate_chat_with_grammar(req, None, radix, on_delta)
    }

    pub fn generate_chat_with_grammar<F>(
        &self,
        req: &GenerateChatRequest<'_>,
        grammar_plan: Option<&StructuredGrammarPlan>,
        radix: &RadixPrefixCache,
        on_token: F,
    ) -> Result<GenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        self.generate_chat_with_options(req, grammar_plan, None, None, radix, on_token)
    }

    pub fn generate_chat_with_options<F>(
        &self,
        req: &GenerateChatRequest<'_>,
        grammar_plan: Option<&StructuredGrammarPlan>,
        tools: Option<&[serde_json::Value]>,
        stop_abort: Option<&AtomicBool>,
        radix: &RadixPrefixCache,
        on_token: F,
    ) -> Result<GenerationOutput, InferError>
    where
        F: FnMut(&str),
    {
        let mut prepared =
            self.prepare_chat(req.messages, !req.media.is_empty(), grammar_plan, tools, None)?;
        if req.envelope.cache_salt.starts_with("anon:")
            || (req.envelope.no_disk_cache && req.envelope.cache_salt.trim().is_empty())
        {
            prepared = prepared.request_local();
        }
        self.generate_prepared_chat(req, grammar_plan, prepared, stop_abort, radix, on_token)
    }

    #[must_use]
    pub fn has_nvme_paged_experts(&self) -> bool {
        self.nvme_pager.is_some()
    }

    #[must_use]
    pub fn is_nvme_direct_io_active(&self) -> bool {
        self.nvme_pager
            .as_ref()
            .is_some_and(|p| p.mmap_fallback.is_none())
    }

    #[must_use]
    pub fn nvme_expert_ram_budget_bytes(&self) -> Option<usize> {
        self.nvme_pager.as_ref().map(|p| p.ram_budget_bytes)
    }

    #[must_use]
    pub fn nvme_expert_ram_used_bytes(&self) -> Option<usize> {
        let pager = self.nvme_pager.as_ref()?;
        let guard = pager.pool.lock().ok()?;
        Some(guard.ram_used_bytes())
    }

    #[must_use]
    pub fn nvme_expert_pool_stats(&self) -> Option<TieredPoolStats> {
        let pager = self.nvme_pager.as_ref()?;
        let guard = pager.pool.lock().ok()?;
        Some(guard.snapshot_stats())
    }

    /// Attaches an optional zero-allocation step-boundary memory pressure hook invoked every 16
    /// decode steps outside any GPU execution lock (returns `false` if already set).
    pub fn set_step_boundary_yield_hook(&self, hook: Arc<dyn Fn(u64) + Send + Sync>) -> bool {
        self.step_boundary_yield_hook.set(hook).is_ok()
    }

    #[inline]
    pub(super) fn poll_step_boundary_yield_at(&self, step_idx: u64) {
        const STEP_YIELD_POLL_INTERVAL: u64 = 16;
        if step_idx.is_multiple_of(STEP_YIELD_POLL_INTERVAL)
            && let Some(hook) = self.step_boundary_yield_hook.get()
        {
            hook(step_idx);
        }
    }

    /// Applies an OS memory pressure ratio `[0.0, 1.0]` to this model's cold expert pager
    /// and Metal Wave 4 L2 host-resident buffers (`MetalSlotSwapPool` / `MetalGdnAnchorCache`),
    /// returning physical RAM bytes released.
    pub fn apply_memory_pressure_ratio(&self, ratio: f64) -> usize {
        self.apply_memory_pressure_ratio_with_mode(ratio, false)
    }

    pub(crate) fn apply_memory_pressure_ratio_with_mode(
        &self,
        ratio: f64,
        non_blocking: bool,
    ) -> usize {
        let mut freed = 0usize;
        if let Some(pager) = self.nvme_pager.as_ref() {
            let guard_opt = if non_blocking {
                pager.pool.try_lock().ok()
            } else {
                pager.pool.lock().ok()
            };
            if let Some(mut guard) = guard_opt {
                freed = freed.saturating_add(guard.apply_memory_pressure_ratio(ratio));
            }
        }
        freed.saturating_add(self.apply_metal_wave4_pressure_ratio(ratio))
    }

    fn apply_metal_wave4_pressure_ratio(&self, ratio: f64) -> usize {
        let clamped = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let Ok(mut wave4) = self.metal_wave4.try_lock() else {
            return 0;
        };
        if clamped >= 1.0 - 1e-9 {
            if wave4.gdn_anchors.is_empty() {
                wave4.gdn_anchors =
                    MetalGdnAnchorCache::new(DEFAULT_METAL_GDN_ANCHOR_BUDGET_BYTES);
            }
            return 0;
        }
        let wave4_ref = &mut *wave4;
        let freed_swap = shrink_metal_slot_swap_l2(&mut wave4_ref.slot_swap, clamped);
        let freed_gdn = shrink_metal_gdn_anchors(
            &mut wave4_ref.gdn_anchors,
            &wave4_ref.slot_swap,
            &self.metal_prefix_snapshot,
            &self.device,
            clamped,
        );
        freed_swap.saturating_add(freed_gdn)
    }

    /// Reconciles `placement` so any model requiring the CPU frontier path honestly reports
    /// `active_execution_backend = AccelBackend::Cpu` before or after weight load.
    pub(crate) fn reconcile_frontier_arch_placement(
        arch: &ModelArchConfig,
        spec: &ModelSpec,
        placement: &mut PlacementDecision,
    ) {
        reconcile_frontier_placement_backend(arch, &[], None, spec, placement);
    }

    pub fn estimate_chat_prompt_tokens(&self, messages: &[crate::runtime::tokenizer::ChatMessageInput]) -> usize {
        let prompt = self.tokenizer.format_chat_prompt(messages);
        self.tokenizer.encode(&prompt, false).len().max(1)
    }

    /// Computes normalized last-token embedding (`final_norm(last_hidden)` + L2 normalization)
    /// for decoder-based embedding models such as `Qwen3-Embedding`.
    pub fn embed_last_token(&self, text: &str) -> Result<(Vec<f32>, usize), InferError> {
        self.embed_last_token_with_policy(text, false)
    }

    pub fn embed_last_token_with_policy(
        &self,
        text: &str,
        no_disk_cache: bool,
    ) -> Result<(Vec<f32>, usize), InferError> {
        HfTokenizer::validate_input_len(text)?;
        let mut ids = self.tokenizer.encode(text, false);
        if ids.is_empty() {
            ids.push(self.arch.bos_token_id.unwrap_or(0));
        }
        let max_ctx = self.effective_max_context_len();
        if ids.len() > max_ctx {
            return Err(InferError::ContextLengthExceeded {
                prompt_tokens: ids.len(),
                max_model_len: max_ctx,
            });
        }
        let mut emb = if let Some(graph) = &self.metal_graph
            && ids.len() <= graph.max_seq_len()
        {
            if self.gdn_layer_count == 0
                && self.gemma4_ple.is_none()
                && self.qwen4.is_none()
            {
                self.embed_metal_microbatched(graph, &ids, no_disk_cache)?
            } else {
                let h = self.arch.hidden_size;
                self.run_metal_oneshot_slot(graph, "__embed__", &ids, no_disk_cache, |g| {
                    let mut hidden = vec![0.0f32; h];
                    g.prefill_last_hidden(&ids, 0, &mut hidden)?;
                    Ok(hidden)
                })?
            }
        } else {
            self.forward_last_hidden(&ids)?
        };
        l2_normalize_slice(&mut emb);
        Ok((emb, ids.len()))
    }

    /// Computes normalized last-token embeddings for a batch of texts, packing GPU-eligible
    /// sequences into chunked `prefill_last_hidden_batch` passes (up to 64 sequences/chunk).
    pub fn embed_batch_last_hidden(
        &self,
        texts: &[String],
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        self.embed_batch_last_hidden_with_policy(texts, false)
    }

    pub fn embed_batch_last_hidden_with_policy(
        &self,
        texts: &[String],
        no_disk_cache: bool,
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            return self
                .embed_last_token_with_policy(&texts[0], no_disk_cache)
                .map(|res| vec![res]);
        }
        let max_ctx = self.effective_max_context_len();
        let bos = self.arch.bos_token_id.unwrap_or(0);
        let mut tokenized = Vec::with_capacity(texts.len());
        for text in texts {
            HfTokenizer::validate_input_len(text)?;
            let mut ids = self.tokenizer.encode(text, false);
            if ids.is_empty() {
                ids.push(bos);
            }
            if ids.len() > max_ctx {
                return Err(InferError::ContextLengthExceeded {
                    prompt_tokens: ids.len(),
                    max_model_len: max_ctx,
                });
            }
            tokenized.push(ids);
        }

        if let Some(graph) = &self.metal_graph
            && self.gdn_layer_count == 0
            && self.gemma4_ple.is_none()
            && self.qwen4.is_none()
            && tokenized.iter().all(|ids| ids.len() <= graph.max_seq_len())
        {
            let hiddens = self.embed_metal_batch_chunked(graph, &tokenized, no_disk_cache)?;
            let out = hiddens
                .into_iter()
                .zip(tokenized.iter())
                .map(|(mut emb, ids)| {
                    l2_normalize_slice(&mut emb);
                    (emb, ids.len())
                })
                .collect();
            return Ok(out);
        }

        let mut out = Vec::with_capacity(tokenized.len());
        for ids in tokenized {
            let mut emb = if let Some(graph) = &self.metal_graph
                && ids.len() <= graph.max_seq_len()
            {
                let h = self.arch.hidden_size;
                self.run_metal_oneshot_slot(graph, "__embed__", &ids, no_disk_cache, |g| {
                    let mut hidden = vec![0.0f32; h];
                    g.prefill_last_hidden(&ids, 0, &mut hidden)?;
                    Ok(hidden)
                })?
            } else {
                self.forward_last_hidden(&ids)?
            };
            l2_normalize_slice(&mut emb);
            out.push((emb, ids.len()));
        }
        Ok(out)
    }

    /// Computes relevance probability in `[0, 1]` for `(query, document)` using
    /// `Qwen3-Reranker`'s prompt template and `yes`/`no` next-token logits.
    pub fn rerank_yes_no(&self, query: &str, document: &str) -> Result<f32, InferError> {
        Ok(self.rerank_yes_no_with_policy(query, document, false)?.0)
    }

    pub fn rerank_yes_no_with_policy(
        &self,
        query: &str,
        document: &str,
        no_disk_cache: bool,
    ) -> Result<(f32, usize), InferError> {
        let (scores, total_tokens) =
            self.rerank_batch_yes_no_with_policy(query, &[document.to_owned()], no_disk_cache)?;
        let score = scores
            .into_iter()
            .next()
            .ok_or_else(|| InferError::InvalidRequest("empty rerank batch".to_owned()))?;
        Ok((score, total_tokens))
    }

    pub fn rerank_batch_yes_no(
        &self,
        query: &str,
        documents: &[String],
    ) -> Result<Vec<f32>, InferError> {
        Ok(self
            .rerank_batch_yes_no_with_policy(query, documents, false)?
            .0)
    }

    /// Computes relevance probabilities + total prompt tokens for a batch of documents sharing `query`.
    pub fn rerank_batch_yes_no_with_policy(
        &self,
        query: &str,
        documents: &[String],
        no_disk_cache: bool,
    ) -> Result<(Vec<f32>, usize), InferError> {
        if documents.is_empty() {
            return Ok((Vec::new(), 0));
        }
        HfTokenizer::validate_input_len(query)?;
        for doc in documents {
            HfTokenizer::validate_input_len(doc)?;
        }
        let (yes_id, no_id) = self.resolve_yes_no_ids()?;
        let max_ctx = self.effective_max_context_len();
        let has_swa = self.min_sliding_window().is_some();

        if let Some(graph) = &self.metal_graph
            && self.gdn_layer_count == 0
            && self.gemma4_ple.is_none()
            && self.qwen4.is_none()
            && !has_swa
        {
            let prefix = format!(
                "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: "
            );
            let prefix_ids = self.tokenizer.encode(&prefix, false);
            if !prefix_ids.is_empty() && prefix_ids.len() + 32 <= graph.max_seq_len().min(max_ctx) {
                let encoded_docs: Vec<Vec<u32>> = documents
                    .iter()
                    .map(|doc| {
                        let suffix = format!(
                            "{doc}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        );
                        self.tokenizer.encode(&suffix, false)
                    })
                    .collect();
                let max_allowed = graph.max_seq_len().min(max_ctx);
                let mut total_prompt_tokens = 0usize;
                for ids in &encoded_docs {
                    let total_len = prefix_ids.len() + ids.len();
                    total_prompt_tokens = total_prompt_tokens.saturating_add(total_len);
                    if total_len > max_allowed {
                        return Err(InferError::ContextLengthExceeded {
                            prompt_tokens: total_len,
                            max_model_len: max_ctx,
                        });
                    }
                }
                // Multi-document requests (`encoded_docs.len() > 1`) already share the long
                // system+instruct+query prefix KV inside a single `prefill_rerank_batch` pass;
                // flattening them across concurrent requests duplicates the shared prefix per
                // document and hurts throughput. Reserve cross-request coalescing for single-doc
                // concurrent requests where no intra-request prefix reuse is sacrificed.
                let _rerank_guard = self.rerank_batch.enter();
                if self.rerank_batch.in_flight() <= 1
                    || encoded_docs.len() > 1
                    || total_prompt_tokens > max_allowed
                {
                    return self.rerank_batch_metal_shared_prefix(
                        self::generation::metal_retrieval::MetalRerankBatchArgs {
                            graph,
                            prefix_ids,
                            encoded_docs: &encoded_docs,
                            total_prompt_tokens,
                            max_allowed,
                            no_disk_cache,
                            yes_id,
                            no_id,
                        },
                    );
                }
                let full_prompts: Vec<Vec<u32>> = encoded_docs
                    .iter()
                    .map(|doc_ids| {
                        let mut full = Vec::with_capacity(prefix_ids.len() + doc_ids.len());
                        full.extend_from_slice(&prefix_ids);
                        full.extend_from_slice(doc_ids);
                        full
                    })
                    .collect();
                let scores = self.rerank_batch.submit_and_wait(
                    self,
                    graph,
                    self::generation::metal_retrieval::RerankBatchSubmitArgs {
                        prefix_ids,
                        encoded_docs,
                        full_prompts,
                        total_prompt_tokens,
                        max_allowed,
                        no_disk_cache,
                        yes_id,
                        no_id,
                    },
                )?;
                return Ok((scores, total_prompt_tokens));
            }
        }

        let mut scores = Vec::with_capacity(documents.len());
        let mut total_prompt_tokens = 0usize;
        let mut logits = vec![0.0f32; self.arch.vocab_size];
        for doc in documents {
            let prompt = build_qwen3_rerank_prompt(query, doc);
            let mut ids = self.tokenizer.encode(&prompt, false);
            if ids.is_empty() {
                ids.push(self.arch.bos_token_id.unwrap_or(0));
            }
            if ids.len() > max_ctx {
                return Err(InferError::ContextLengthExceeded {
                    prompt_tokens: ids.len(),
                    max_model_len: max_ctx,
                });
            }
            total_prompt_tokens = total_prompt_tokens.saturating_add(ids.len());
            if let Some(graph) = &self.metal_graph
                && ids.len() <= graph.max_seq_len()
            {
                let h = self.arch.hidden_size;
                if let Ok(hidden) = self.run_metal_oneshot_slot(
                    graph,
                    "__rerank_fb__",
                    &ids,
                    no_disk_cache,
                    |g| {
                        let mut buf = vec![0.0f32; h];
                        g.prefill_last_hidden(&ids, 0, &mut buf)?;
                        Ok(buf)
                    },
                ) {
                    scores.push(self.score_yes_no_hidden(&hidden, yes_id, no_id)?);
                    continue;
                }
                self.run_metal_oneshot_slot(graph, "__rerank_fb__", &ids, no_disk_cache, |g| {
                    let _ = g.prefill_tokens(&ids, 0, Some(&mut logits))?;
                    Ok(())
                })?;
            } else {
                let norm_last = self.forward_last_hidden(&ids)?;
                scores.push(self.score_yes_no_hidden(&norm_last, yes_id, no_id)?);
                continue;
            }
            scores.push(rerank_yes_no_probability(logits[yes_id], logits[no_id]));
        }
        Ok((scores, total_prompt_tokens))
    }

    fn score_yes_no_hidden(
        &self,
        hidden: &[f32],
        yes_id: usize,
        no_id: usize,
    ) -> Result<f32, InferError> {
        let (mut yes_logit, mut no_logit) = if let Some(head) = &self.lm_head {
            let pair = head.dot_selected_rows(&self.device, &[yes_id, no_id], hidden)?;
            (pair[0], pair[1])
        } else if let Some((cy, cn, ref yes_row, ref no_row)) = self.rerank_yes_no_tied
            && cy == yes_id
            && cn == no_id
        {
            let mut yl = 0.0f32;
            let mut nl = 0.0f32;
            for ((&x, &wy), &wn) in hidden.iter().zip(yes_row.iter()).zip(no_row.iter()) {
                yl += x * wy;
                nl += x * wn;
            }
            (yl, nl)
        } else {
            let h = self.arch.hidden_size;
            if (yes_id + 1).saturating_mul(h) > self.embed_tokens.len()
                || (no_id + 1).saturating_mul(h) > self.embed_tokens.len()
            {
                return Err(InferError::InvalidRequest(
                    "rerank scoring unavailable: CPU embedding table released on offload model"
                        .to_owned(),
                ));
            }
            let yes_row = &self.embed_tokens[yes_id * h..(yes_id + 1) * h];
            let no_row = &self.embed_tokens[no_id * h..(no_id + 1) * h];
            let mut yl = 0.0f32;
            let mut nl = 0.0f32;
            for ((&x, &wy), &wn) in hidden.iter().zip(yes_row.iter()).zip(no_row.iter()) {
                yl += x * wy;
                nl += x * wn;
            }
            (yl, nl)
        };
        if let Some(cap) = self.arch.final_logit_softcapping
            && cap > 0.0
        {
            yes_logit = cap * (yes_logit / cap).tanh();
            no_logit = cap * (no_logit / cap).tanh();
        }
        Ok(rerank_yes_no_probability(yes_logit, no_logit))
    }

    fn resolve_yes_no_ids(&self) -> Result<(usize, usize), InferError> {
        let lookup = |word: &str| -> Option<usize> {
            self.tokenizer
                .token_id(word)
                .or_else(|| {
                    let enc = self.tokenizer.encode(word, false);
                    enc.first().copied()
                })
                .map(|id| id as usize)
        };
        let yes_id = lookup("yes").ok_or_else(|| {
            InferError::InvalidArtifact("tokenizer missing 'yes' token for reranking".to_owned())
        })?;
        let no_id = lookup("no").ok_or_else(|| {
            InferError::InvalidArtifact("tokenizer missing 'no' token for reranking".to_owned())
        })?;
        if yes_id >= self.arch.vocab_size || no_id >= self.arch.vocab_size {
            return Err(InferError::InvalidArtifact(
                "rerank 'yes'/'no' token ID exceeds vocab_size".to_owned(),
            ));
        }
        Ok((yes_id, no_id))
    }

    pub(super) fn uses_frontier_cpu_path(&self) -> bool {
        uses_frontier_cpu_path_for_backend(
            &self.arch,
            &self.layers,
            &self.frontier,
            self.active_execution_backend(),
        )
    }

    pub(super) fn grammar_factory(&self) -> Result<&Arc<ParserFactory>, InferError> {
        let res = self.grammar_factory.get_or_init(|| {
            let mut factory = ParserFactory::new_simple(&self.tok_env)
                .map_err(|e| format!("failed to build llguidance ParserFactory: {e}"))?;
            factory.quiet();
            Ok(Arc::new(factory))
        });
        match res {
            Ok(f) => Ok(f),
            Err(msg) => Err(InferError::InvalidRequest(msg.clone())),
        }
    }
}

/// Resolves effective maximum context length up to native `max_position_embeddings`,
/// auto-fitting Global KV budget against device VRAM/UMA using the exact physical KV layout
/// when `requested` is `None`.
fn resolve_effective_max_context(
    device: &HalDevice,
    arch: &ModelArchConfig,
    quant: QuantizationMode,
    kv_cache_dtype: KvCacheDtype,
    requested: Option<usize>,
) -> usize {
    resolve_effective_max_context_for_info(device.info(), arch, quant, kv_cache_dtype, requested)
}

fn resolve_effective_max_context_for_info(
    device_info: &HalDeviceInfo,
    arch: &ModelArchConfig,
    quant: QuantizationMode,
    kv_cache_dtype: KvCacheDtype,
    requested: Option<usize>,
) -> usize {
    let native = arch.max_position_embeddings.max(1);
    if let Some(req) = requested
        && req > 0
    {
        return req.min(native);
    }
    let kv_layout = resolve_kv_layout_for_dtype(device_info, kv_cache_dtype, false);
    let kv_elem_bytes = u64::from(kv_layout.bytes_per_elem);
    let kv_scale_bytes = u64::from(kv_layout.scale_bytes_per_head);
    let mut global_kv_bytes_per_tok: u64 = 0;
    for l in 0..arch.num_hidden_layers {
        if arch.is_linear_attention_layer(l)
            || arch.is_mamba2_layer(l)
            || arch.is_sliding_attention_layer(l)
            || arch.kv_source_layer(l).is_some()
        {
            continue;
        }
        if arch.is_mla() {
            let latent_elems = (arch.kv_lora_rank + arch.qk_rope_head_dim) as u64;
            global_kv_bytes_per_tok =
                global_kv_bytes_per_tok.saturating_add(latent_elems.saturating_mul(4));
            continue;
        }
        let kvh = arch
            .num_global_key_value_heads
            .unwrap_or(arch.num_key_value_heads) as u64;
        let hd = arch.global_head_dim.unwrap_or(arch.head_dim) as u64;
        let per_side = kvh
            .saturating_mul(hd)
            .saturating_mul(kv_elem_bytes)
            .saturating_add(kvh.saturating_mul(kv_scale_bytes));
        global_kv_bytes_per_tok =
            global_kv_bytes_per_tok.saturating_add(2_u64.saturating_mul(per_side));
    }
    if global_kv_bytes_per_tok == 0 {
        return native;
    }
    let vram_total = device_info.total_memory_bytes;
    if vram_total == 0 {
        return native;
    }
    let bpp = match quant {
        QuantizationMode::W4Hadamard | QuantizationMode::Nvfp4Native | QuantizationMode::GgufNative => 0.60,
        QuantizationMode::W8HadamardAuto
        | QuantizationMode::W8a16
        | QuantizationMode::Fp8Native
        | QuantizationMode::Auto => 1.08,
        QuantizationMode::Float => 2.10,
    };
    let est_weight_bytes = (arch.estimated_param_count() as f64 * bpp) as u64;
    let usable_kv_budget = ((vram_total as f64 * 0.78) as u64)
        .saturating_sub(est_weight_bytes)
        .max(512 * 1024 * 1024);
    let fit = (usable_kv_budget / global_kv_bytes_per_tok) as usize;
    let aligned = if fit >= 4096 {
        (fit / 4096) * 4096
    } else {
        fit.max(1024)
    };
    aligned.min(native).max(native.min(4096))
}

fn hash_sampled_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    if bytes.len() <= 4096 {
        hasher.update(bytes);
        return;
    }
    let mid = (bytes.len() - 1024) / 2;
    hasher.update(&bytes[..1024]);
    hasher.update(&bytes[mid..mid + 1024]);
    hasher.update(&bytes[bytes.len() - 1024..]);
}

fn hash_f32_slice_sample(hasher: &mut Sha256, vals: &[f32]) {
    hasher.update((vals.len() as u64).to_le_bytes());
    hash_sampled_bytes(hasher, bytemuck::cast_slice(vals));
}

fn dequantize_ggml_view_row_into(view: &GgmlRawView, row_idx: usize, out: &mut [f32]) -> bool {
    if row_idx >= view.out_dim || out.len() != view.in_dim {
        return false;
    }
    let Ok(row_bytes) = view.kind.row_bytes(view.in_dim) else {
        return false;
    };
    let Some(start) = row_idx.checked_mul(row_bytes) else {
        return false;
    };
    let Some(end) = start.checked_add(row_bytes) else {
        return false;
    };
    let raw = view.as_bytes();
    if end > raw.len() {
        return false;
    }
    prism_hal::dequant_ggml_row(view.kind, view.in_dim, &raw[start..end], out).is_ok()
}

fn dequantize_ggml_view_row(view: &GgmlRawView, row_idx: usize) -> Option<Vec<f32>> {
    let mut row = vec![0.0f32; view.in_dim];
    dequantize_ggml_view_row_into(view, row_idx, &mut row).then_some(row)
}

fn dequantize_ggml_view_to_f32(view: &GgmlRawView) -> Result<Vec<f32>, InferError> {
    let row_bytes = view.kind.row_bytes(view.in_dim).map_err(|err| {
        InferError::InvalidArtifact(format!("invalid GGML embedding row layout: {err}"))
    })?;
    let total_elems = view.out_dim.checked_mul(view.in_dim).ok_or_else(|| {
        InferError::InvalidArtifact("GGML embedding element count overflow".to_owned())
    })?;
    let raw = view.as_bytes();
    let mut out = vec![0.0f32; total_elems];
    for r in 0..view.out_dim {
        let start = r.checked_mul(row_bytes).ok_or_else(|| {
            InferError::InvalidArtifact("GGML embedding byte offset overflow".to_owned())
        })?;
        let end = start.checked_add(row_bytes).ok_or_else(|| {
            InferError::InvalidArtifact("GGML embedding byte range overflow".to_owned())
        })?;
        if end > raw.len() {
            return Err(InferError::InvalidArtifact(format!(
                "GGML embedding row {r} exceeds view length {}",
                raw.len()
            )));
        }
        prism_hal::dequant_ggml_row(
            view.kind,
            view.in_dim,
            &raw[start..end],
            &mut out[r * view.in_dim..(r + 1) * view.in_dim],
        )
        .map_err(|err| {
            InferError::InvalidArtifact(format!("GGML embedding row {r} dequant failed: {err}"))
        })?;
    }
    Ok(out)
}

const NVME_FP_SAMPLE_BYTES: usize = 256;

fn hash_disk_span_head_tail(
    hasher: &mut Sha256,
    file: &mut File,
    file_offset: u64,
    byte_len: usize,
) {
    hasher.update(file_offset.to_le_bytes());
    hasher.update((byte_len as u64).to_le_bytes());
    if byte_len == 0 {
        return;
    }
    let head_len = byte_len.min(NVME_FP_SAMPLE_BYTES);
    let mut buf = [0u8; NVME_FP_SAMPLE_BYTES];
    if file.seek(SeekFrom::Start(file_offset)).is_ok()
        && file.read_exact(&mut buf[..head_len]).is_ok()
    {
        hasher.update(&buf[..head_len]);
    }
    if byte_len > head_len {
        let tail_len = (byte_len - head_len).min(NVME_FP_SAMPLE_BYTES);
        let tail_off = file_offset.saturating_add((byte_len - tail_len) as u64);
        if file.seek(SeekFrom::Start(tail_off)).is_ok()
            && file.read_exact(&mut buf[..tail_len]).is_ok()
        {
            hasher.update(&buf[..tail_len]);
        }
    }
}

fn resolve_prism_v3_fp_path(
    prism_path: Option<&Path>,
    model_dir: &Path,
) -> Option<PathBuf> {
    if let Some(pp) = prism_path {
        return pp.is_file().then(|| pp.to_path_buf());
    }
    if model_dir.is_file() {
        return Some(model_dir.to_path_buf());
    }
    let model_prism = model_dir.join("model.prism");
    if model_prism.is_file() {
        return Some(model_prism);
    }
    let entries = std::fs::read_dir(model_dir).ok()?;
    let mut found: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|ext| ext.to_str()) == Some("prism"))
        .collect();
    (found.len() == 1).then(|| found.remove(0))
}

fn open_cached_file<'a>(
    cache: &'a mut HashMap<PathBuf, File>,
    path: &Path,
) -> Option<&'a mut File> {
    if !cache.contains_key(path) {
        let f = File::open(path).ok()?;
        cache.insert(path.to_path_buf(), f);
    }
    cache.get_mut(path)
}

fn hash_gguf_nvme_expert_from_store(
    hasher: &mut Sha256,
    gguf: &GgufStore,
    files: &mut HashMap<PathBuf, File>,
    layer_idx: u16,
    expert_id: u16,
) -> bool {
    let e = usize::from(expert_id);
    let prefix_cands = [
        format!("model.layers.{layer_idx}.mlp.experts"),
        format!("model.language_model.layers.{layer_idx}.mlp.experts"),
    ];
    for pfx in prefix_cands {
        if let Some(gu) = gguf.shard_file_span_3d_expert(&format!("{pfx}.gate_up_proj"), e)
            && let Some(dn) = gguf.shard_file_span_3d_expert(&format!("{pfx}.down_proj"), e)
        {
            if let Some(f) = open_cached_file(files, &gu.shard_path) {
                hash_disk_span_head_tail(hasher, f, gu.file_offset, gu.byte_len);
            }
            if let Some(f) = open_cached_file(files, &dn.shard_path) {
                hash_disk_span_head_tail(hasher, f, dn.file_offset, dn.byte_len);
            }
            return true;
        }
        if let Some(g) = gguf.shard_file_span_3d_expert(&format!("{pfx}.gate_proj"), e)
            && let Some(u) = gguf.shard_file_span_3d_expert(&format!("{pfx}.up_proj"), e)
            && let Some(d) = gguf.shard_file_span_3d_expert(&format!("{pfx}.down_proj"), e)
        {
            for span in [&g, &u, &d] {
                if let Some(f) = open_cached_file(files, &span.shard_path) {
                    hash_disk_span_head_tail(hasher, f, span.file_offset, span.byte_len);
                }
            }
            return true;
        }
    }
    let blk_gate_up = format!("blk.{layer_idx}.ffn_gate_up_exps.weight");
    let blk_down = format!("blk.{layer_idx}.ffn_down_exps.weight");
    if let Some(gu) = gguf.shard_file_span_3d_expert(&blk_gate_up, e)
        && let Some(dn) = gguf.shard_file_span_3d_expert(&blk_down, e)
    {
        if let Some(f) = open_cached_file(files, &gu.shard_path) {
            hash_disk_span_head_tail(hasher, f, gu.file_offset, gu.byte_len);
        }
        if let Some(f) = open_cached_file(files, &dn.shard_path) {
            hash_disk_span_head_tail(hasher, f, dn.file_offset, dn.byte_len);
        }
        return true;
    }
    let blk_gate = format!("blk.{layer_idx}.ffn_gate_exps.weight");
    let blk_up = format!("blk.{layer_idx}.ffn_up_exps.weight");
    if let Some(g) = gguf.shard_file_span_3d_expert(&blk_gate, e)
        && let Some(u) = gguf.shard_file_span_3d_expert(&blk_up, e)
        && let Some(d) = gguf.shard_file_span_3d_expert(&blk_down, e)
    {
        for span in [&g, &u, &d] {
            if let Some(f) = open_cached_file(files, &span.shard_path) {
                hash_disk_span_head_tail(hasher, f, span.file_offset, span.byte_len);
            }
        }
        return true;
    }
    false
}

fn hash_nvme_paged_disk_bytes(
    hasher: &mut Sha256,
    nvme_pager: Option<&NvmeExpertPager>,
    model_dir: &Path,
    prism_path: Option<&Path>,
) {
    let Some(pager) = nvme_pager else {
        return;
    };
    let mut files: HashMap<PathBuf, File> = HashMap::new();
    if let Some(fallback) = &pager.mmap_fallback {
        let mut keys: Vec<ExpertKey> = fallback.entries.keys().copied().collect();
        keys.sort_unstable_by_key(|k| (k.layer_idx, k.expert_id));
        hasher.update(b"nvme_mmap\0");
        hasher.update((keys.len() as u64).to_le_bytes());
        for key in keys {
            hasher.update(key.layer_idx.to_le_bytes());
            hasher.update(key.expert_id.to_le_bytes());
            if let Some(meta) = fallback.entries.get(&key) {
                for span in [&meta.entry.gate, &meta.entry.down]
                    .into_iter()
                    .chain(meta.entry.up.as_ref())
                {
                    if let Some(f) = open_cached_file(&mut files, &span.shard_path) {
                        hash_disk_span_head_tail(hasher, f, span.file_offset, span.byte_len);
                    }
                }
            }
        }
        return;
    }
    let Ok(pool) = pager.pool.lock() else {
        return;
    };
    let Some(backing) = pool.nvme_backing() else {
        return;
    };
    let mut entries: Vec<_> = backing.layout().iter().collect();
    entries.sort_unstable_by_key(|(k, _)| *k);
    hasher.update(b"nvme_direct\0");
    hasher.update((entries.len() as u64).to_le_bytes());
    if !backing.is_gguf_shards() {
        let Some(p_path) = resolve_prism_v3_fp_path(prism_path, model_dir) else {
            return;
        };
        let Some(file) = open_cached_file(&mut files, &p_path) else {
            return;
        };
        for ((layer_idx, expert_id), span) in entries {
            hasher.update(layer_idx.to_le_bytes());
            hasher.update(expert_id.to_le_bytes());
            let len = usize::try_from(span.byte_len).unwrap_or(usize::MAX);
            hash_disk_span_head_tail(hasher, file, span.file_offset, len);
        }
        return;
    }
    let gguf = GgufStore::open_dir_or_file(model_dir).ok();
    for ((layer_idx, expert_id), span) in entries {
        hasher.update(layer_idx.to_le_bytes());
        hasher.update(expert_id.to_le_bytes());
        if let Some(store) = gguf.as_ref() {
            if hash_gguf_nvme_expert_from_store(hasher, store, &mut files, layer_idx, expert_id) {
                continue;
            }
            if let [single] = store.shard_paths()
                && let Some(f) = open_cached_file(&mut files, single)
            {
                let len = usize::try_from(span.byte_len).unwrap_or(usize::MAX);
                hash_disk_span_head_tail(hasher, f, span.file_offset, len);
            }
        }
    }
}

fn hash_linear_layer_fp(hasher: &mut Sha256, layer: &LinearLayer) {
    hasher.update((layer.out_dim() as u64).to_le_bytes());
    hasher.update((layer.in_dim() as u64).to_le_bytes());
    match &layer.storage {
        LinearStorage::F32 { weights, .. } => {
            hasher.update([0]);
            hash_f32_slice_sample(hasher, weights);
        }
        LinearStorage::W8Hadamard { mat, .. } => {
            hasher.update([1]);
            hash_sampled_bytes(hasher, bytemuck::cast_slice(&mat.weights_q8));
            hash_f32_slice_sample(hasher, &mat.scales);
        }
        LinearStorage::W4Hadamard { mat, .. } => {
            hasher.update([2]);
            hash_sampled_bytes(hasher, &mat.weights_q4_packed);
            hash_f32_slice_sample(hasher, &mat.scales);
        }
        LinearStorage::GgmlQuant { view, .. } => {
            hasher.update([3]);
            hash_sampled_bytes(hasher, view.as_bytes());
        }
        LinearStorage::Fp8 { mat, .. } | LinearStorage::Nvfp4 { mat, .. } => {
            hasher.update([4]);
            hash_sampled_bytes(hasher, &mat.weights);
            hash_f32_slice_sample(hasher, &mat.scales);
        }
    }
    if let Some(bias) = &layer.bias {
        hash_f32_slice_sample(hasher, bias);
    }
}

fn compute_weight_fingerprint(
    parts: &ModelInitParts,
    spec: &ModelSpec,
    prism_fp: Option<&str>,
    model_dir: &Path,
    prism_path: Option<&Path>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"prism.model.weight_fp.v3\0");
    hasher.update((parts.model_id.len() as u64).to_le_bytes());
    hasher.update(parts.model_id.as_bytes());
    hasher.update((parts.arch.model_type.len() as u64).to_le_bytes());
    hasher.update(parts.arch.model_type.as_bytes());
    hasher.update((parts.arch.num_hidden_layers as u64).to_le_bytes());
    hasher.update((parts.arch.hidden_size as u64).to_le_bytes());
    hasher.update((parts.arch.vocab_size as u64).to_le_bytes());
    hasher.update((parts.arch.num_experts as u64).to_le_bytes());
    hasher.update((spec.path.len() as u64).to_le_bytes());
    hasher.update(spec.path.as_bytes());
    let quant_tag = format!("{:?}", parts.quant);
    hasher.update((quant_tag.len() as u64).to_le_bytes());
    hasher.update(quant_tag.as_bytes());
    if let Some(fp) = prism_fp {
        hasher.update(b"prism\0");
        hasher.update((fp.len() as u64).to_le_bytes());
        hasher.update(fp.as_bytes());
    }

    if !parts.embed_tokens.is_empty() {
        hash_f32_slice_sample(&mut hasher, &parts.embed_tokens);
    } else if let Some(view) = parts.embed_ggml_view.as_ref() {
        hasher.update(b"ggml_embed\0");
        hasher.update(view.kind.ggml_type_id().to_le_bytes());
        hasher.update((view.out_dim as u64).to_le_bytes());
        hasher.update((view.in_dim as u64).to_le_bytes());
        hasher.update((view.byte_len as u64).to_le_bytes());
        hash_sampled_bytes(&mut hasher, view.as_bytes());
    } else {
        hash_f32_slice_sample(&mut hasher, &parts.embed_tokens);
    }
    hash_f32_slice_sample(&mut hasher, &parts.final_norm);
    for (idx, layer) in parts.layers.iter().enumerate() {
        hasher.update((idx as u64).to_le_bytes());
        hash_f32_slice_sample(&mut hasher, &layer.input_norm);
        hash_f32_slice_sample(&mut hasher, &layer.post_attn_norm);
        if let Some(n) = &layer.attn_post_norm {
            hash_f32_slice_sample(&mut hasher, n);
        }
        if let Some(n) = &layer.mlp_post_norm {
            hash_f32_slice_sample(&mut hasher, n);
        }
        hasher.update(layer.layer_scalar.to_le_bytes());
        match &layer.attn {
            LayerAttention::FullAttn(a) => {
                hash_linear_layer_fp(&mut hasher, &a.q_proj);
                if let Some(k) = &a.k_proj {
                    hash_linear_layer_fp(&mut hasher, k);
                }
                if let Some(v) = &a.v_proj {
                    hash_linear_layer_fp(&mut hasher, v);
                }
                hash_linear_layer_fp(&mut hasher, &a.o_proj);
                if let Some(qn) = &a.q_norm {
                    hash_f32_slice_sample(&mut hasher, qn);
                }
                if let Some(kn) = &a.k_norm {
                    hash_f32_slice_sample(&mut hasher, kn);
                }
                if let Some(sinks) = &a.attn_sinks {
                    hash_f32_slice_sample(&mut hasher, sinks);
                }
            }
            LayerAttention::LinearGdn(g) => {
                hash_linear_layer_fp(&mut hasher, &g.in_proj_qkv);
                hash_linear_layer_fp(&mut hasher, &g.in_proj_z);
                hash_linear_layer_fp(&mut hasher, &g.in_proj_a);
                hash_linear_layer_fp(&mut hasher, &g.in_proj_b);
                hash_linear_layer_fp(&mut hasher, &g.out_proj);
                hash_f32_slice_sample(&mut hasher, &g.conv1d_weight);
                hash_f32_slice_sample(&mut hasher, &g.a_log);
                hash_f32_slice_sample(&mut hasher, &g.dt_bias);
                hash_f32_slice_sample(&mut hasher, &g.norm_weight);
            }
            LayerAttention::Mamba2(m) => {
                hash_linear_layer_fp(&mut hasher, &m.in_proj);
                hash_linear_layer_fp(&mut hasher, &m.out_proj);
            }
            LayerAttention::Mla(mla) => {
                hasher.update(b"mla\0");
                hasher.update((mla.layer_idx() as u64).to_le_bytes());
                hasher.update([u8::from(mla.indexer().is_some())]);
            }
        }
        match &layer.mlp {
            MlpBlock::Dense(d) => {
                hash_linear_layer_fp(&mut hasher, &d.gate_proj);
                hash_linear_layer_fp(&mut hasher, &d.up_proj);
                hash_linear_layer_fp(&mut hasher, &d.down_proj);
            }
            MlpBlock::SparseMoe(s) => {
                hash_linear_layer_fp(&mut hasher, &s.router);
                if let Some(bias) = &s.e_score_correction_bias {
                    hash_f32_slice_sample(&mut hasher, bias);
                }
                for e in &s.experts {
                    hash_linear_layer_fp(&mut hasher, &e.gate_proj);
                    hash_linear_layer_fp(&mut hasher, &e.up_proj);
                    hash_linear_layer_fp(&mut hasher, &e.down_proj);
                }
                if let Some(shared) = &s.shared_expert {
                    hash_linear_layer_fp(&mut hasher, &shared.gate_proj);
                    hash_linear_layer_fp(&mut hasher, &shared.up_proj);
                    hash_linear_layer_fp(&mut hasher, &shared.down_proj);
                }
                if let Some(sg) = &s.shared_expert_gate {
                    hash_linear_layer_fp(&mut hasher, sg);
                }
                if let Some(paged) = &s.nvme_paged {
                    hasher.update([0x50]);
                    hasher.update(paged.layer_idx.to_le_bytes());
                    hasher.update((paged.num_experts as u64).to_le_bytes());
                    hasher.update((paged.inter_dim as u64).to_le_bytes());
                    hasher.update((paged.in_dim as u64).to_le_bytes());
                    hasher.update((paged.out_dim as u64).to_le_bytes());
                    hasher.update(paged.sample_bytes.to_le_bytes());
                }
            }
            MlpBlock::FusedSparseMoe(s) => {
                hash_linear_layer_fp(&mut hasher, &s.router);
                if let Some(bias) = &s.e_score_correction_bias {
                    hash_f32_slice_sample(&mut hasher, bias);
                }
                for e in &s.experts {
                    hash_linear_layer_fp(&mut hasher, &e.gate_up_proj);
                    hash_linear_layer_fp(&mut hasher, &e.down_proj);
                }
                if let Some(shared) = &s.shared_expert {
                    hash_linear_layer_fp(&mut hasher, &shared.gate_proj);
                    hash_linear_layer_fp(&mut hasher, &shared.up_proj);
                    hash_linear_layer_fp(&mut hasher, &shared.down_proj);
                }
                if let Some(sg) = &s.shared_expert_gate {
                    hash_linear_layer_fp(&mut hasher, sg);
                }
                if let Some(paged) = &s.nvme_paged {
                    hasher.update([0x51]);
                    hasher.update(paged.layer_idx.to_le_bytes());
                    hasher.update((paged.num_experts as u64).to_le_bytes());
                    hasher.update((paged.inter_dim as u64).to_le_bytes());
                    hasher.update((paged.in_dim as u64).to_le_bytes());
                    hasher.update((paged.out_dim as u64).to_le_bytes());
                    hasher.update(paged.sample_bytes.to_le_bytes());
                }
            }
            MlpBlock::Gemma4ParallelMoe(g) => {
                hash_linear_layer_fp(&mut hasher, &g.router_proj);
                hash_linear_layer_fp(&mut hasher, &g.dense.gate_proj);
                hash_linear_layer_fp(&mut hasher, &g.dense.up_proj);
                hash_linear_layer_fp(&mut hasher, &g.dense.down_proj);
                for e in &g.experts {
                    hash_linear_layer_fp(&mut hasher, &e.gate_up_proj);
                    hash_linear_layer_fp(&mut hasher, &e.down_proj);
                }
            }
        }
    }
    hash_nvme_paged_disk_bytes(&mut hasher, parts.nvme_pager.as_deref(), model_dir, prism_path);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

struct LoadCausalModelParams<'a> {
    device: &'a HalDevice,
    model_id: String,
    model_dir: &'a Path,
    prism_path: Option<&'a Path>,
    arch: ModelArchConfig,
    quant: QuantizationMode,
    spec: &'a ModelSpec,
    placement: PlacementDecision,
    requested_max_ctx: Option<usize>,
}

struct ModelInitContext<'a> {
    device: &'a HalDevice,
    gen_defaults: GenerationConfigDefaults,
    spec: &'a ModelSpec,
    placement: PlacementDecision,
    requested_max_ctx: Option<usize>,
    prism_fp: Option<&'a str>,
    model_dir: &'a Path,
    prism_path: Option<&'a Path>,
}

fn l2_swap_resident_bytes(slot_swap: &MetalSlotSwapPool) -> usize {
    slot_swap
        .entries()
        .iter()
        .filter(|e| e.tier == MetalSwapTier::L2PinnedRam)
        .fold(0usize, |acc, e| {
            acc.saturating_add(e.num_blocks.saturating_mul(e.kv_block_bytes))
        })
}

fn shrink_metal_slot_swap_l2(slot_swap: &mut MetalSlotSwapPool, clamped: f64) -> usize {
    let l2_before = l2_swap_resident_bytes(slot_swap);
    if l2_before > 0 {
        let target_l2 = ((l2_before as f64) * clamped).floor() as usize;
        let mut salts_by_lru: HashMap<String, u64> = HashMap::new();
        for entry in slot_swap.entries() {
            if entry.tier != MetalSwapTier::L2PinnedRam {
                continue;
            }
            salts_by_lru
                .entry(entry.cache_salt.clone())
                .and_modify(|seq| *seq = (*seq).min(entry.last_used_seq))
                .or_insert(entry.last_used_seq);
        }
        let mut ordered: Vec<(u64, String)> =
            salts_by_lru.into_iter().map(|(s, seq)| (seq, s)).collect();
        ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, salt) in ordered {
            if l2_swap_resident_bytes(slot_swap) <= target_l2 {
                break;
            }
            slot_swap.purge_salt(&salt);
        }
    }
    let l2_after = l2_swap_resident_bytes(slot_swap);
    if slot_swap.entries().is_empty() {
        drop(std::mem::take(slot_swap));
    }
    l2_before.saturating_sub(l2_after)
}

fn shrink_metal_gdn_anchors(
    gdn_anchors: &mut MetalGdnAnchorCache,
    slot_swap: &MetalSlotSwapPool,
    prefix_snapshot: &RwLock<MetalPrefixSnapshotSlots>,
    device: &HalDevice,
    clamped: f64,
) -> usize {
    let gdn_before = gdn_anchors.total_bytes();
    if gdn_before == 0 {
        return 0;
    }
    let target_gdn = ((gdn_before as f64) * clamped).floor() as usize;
    if target_gdn > 0 {
        let mut salts: Vec<(u64, String)> = slot_swap
            .entries()
            .iter()
            .map(|e| (e.last_used_seq, e.cache_salt.clone()))
            .collect();
        salts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, salt) in salts {
            if gdn_anchors.total_bytes() <= target_gdn {
                break;
            }
            gdn_anchors.purge_salt(&salt, device);
        }
        if gdn_anchors.total_bytes() > target_gdn
            && let Ok(snap) = prefix_snapshot.try_read()
        {
            for entry in snap.iter().flatten() {
                if gdn_anchors.total_bytes() <= target_gdn {
                    break;
                }
                gdn_anchors.purge_salt(&entry.0, device);
            }
        }
    }
    if gdn_anchors.total_bytes() > target_gdn {
        let scaled_cap = ((DEFAULT_METAL_GDN_ANCHOR_BUDGET_BYTES as f64) * clamped)
            .floor()
            .max(1024.0) as usize;
        let old = std::mem::replace(gdn_anchors, MetalGdnAnchorCache::new(scaled_cap));
        drop(old);
    }
    gdn_before.saturating_sub(gdn_anchors.total_bytes())
}

#[cfg(test)]
mod nvme_moe_tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use prism_hal::HalDevice;
    use prism_protocol::{
        AccelBackend, EngineSubmitEnvelope, HardwareConfig, ModelSpec, PlacementTier,
        QuantizationMode,
    };

    use super::types::DecodeScratch;
    use super::{CausalLmModel, GenerateChatRequest, SamplingParams};
    use crate::placement::config::ModelArchConfig;
    use crate::placement::solver::solve_placement;
    use crate::scheduler::radix::RadixPrefixCache;
    use crate::runtime::tokenizer::ChatMessageInput;

    enum TestGgufKv {
        Str(&'static str, String),
        U32(&'static str, u32),
        F32(&'static str, f32),
        Bool(&'static str, bool),
        StrArray(&'static str, Vec<String>),
    }

    struct TestGgufTensor {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        bytes: Vec<u8>,
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_gguf_kv(buf: &mut Vec<u8>, kv: &TestGgufKv) {
        match kv {
            TestGgufKv::Str(k, v) => {
                push_gguf_str(buf, k);
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(buf, v);
            }
            TestGgufKv::U32(k, v) => {
                push_gguf_str(buf, k);
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            TestGgufKv::F32(k, v) => {
                push_gguf_str(buf, k);
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            TestGgufKv::Bool(k, v) => {
                push_gguf_str(buf, k);
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.push(u8::from(*v));
            }
            TestGgufKv::StrArray(k, vals) => {
                push_gguf_str(buf, k);
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&8u32.to_le_bytes());
                buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                for s in vals {
                    push_gguf_str(buf, s);
                }
            }
        }
    }

    fn write_test_gguf_shard(
        path: &Path,
        kvs: &[TestGgufKv],
        tensors: &[TestGgufTensor],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            push_gguf_kv(&mut buf, kv);
        }

        let mut data_payload = Vec::new();
        for t in tensors {
            while !data_payload.len().is_multiple_of(32) {
                data_payload.push(0);
            }
            let rel_off = data_payload.len() as u64;
            data_payload.extend_from_slice(&t.bytes);

            push_gguf_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&t.ggml_type.to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.extend_from_slice(&data_payload);
        std::fs::write(path, buf)?;
        Ok(())
    }

    fn f32_tensor(name: impl Into<String>, dims: Vec<u64>, vals: &[f32]) -> TestGgufTensor {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(vals));
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        TestGgufTensor {
            name: name.into(),
            dims,
            ggml_type: 0,
            bytes,
        }
    }

    fn mxfp4_3d_expert_tensor(
        name: impl Into<String>,
        in_dim: usize,
        out_dim: usize,
        num_experts: usize,
        seed: usize,
    ) -> TestGgufTensor {
        // MXFP4 block: 32 elements -> 17 bytes (1 byte UE8M0 scale + 16 packed nibble bytes)
        let nibbles = [0x11u8, 0x23, 0x45, 0x92, 0xa3, 0x1c, 0x2a, 0x54];
        let blocks_per_row = in_dim / 32;
        let mut bytes = Vec::with_capacity(num_experts * out_dim * blocks_per_row * 17);
        for e in 0..num_experts {
            for r in 0..out_dim {
                for b in 0..blocks_per_row {
                    let scale = 123u8 + (((e * 5 + r * 3 + b + seed) % 5) as u8);
                    bytes.push(scale);
                    for i in 0..16 {
                        let nib = nibbles[(e * 11 + r * 7 + b * 3 + i + seed) % nibbles.len()];
                        bytes.push(nib);
                    }
                }
            }
        }
        TestGgufTensor {
            name: name.into(),
            dims: vec![in_dim as u64, out_dim as u64, num_experts as u64],
            ggml_type: 39,
            bytes,
        }
    }

    fn write_synthetic_multilayer_3d_gguf_moe(
        dir: &Path,
        arch_name: &str,
        with_expert_biases: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let vocab = 16usize;
        let h = 32usize;
        let inter = 32usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let is_gpt_oss = arch_name == "gpt-oss";

        let tokens: Vec<String> = [
            "h", "e", "l", "o", "a", "b", "c", "d", " ", "x", "y", "z", "<think>", "</think>",
            "<|im_start|>", "<|im_end|>",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let mut kvs = vec![
            TestGgufKv::Str("general.architecture", arch_name.to_owned()),
            TestGgufKv::U32("qwen3moe.block_count", 2),
            TestGgufKv::U32("qwen3moe.embedding_length", h as u32),
            TestGgufKv::U32("qwen3moe.feed_forward_length", inter as u32),
            TestGgufKv::U32("qwen3moe.expert_feed_forward_length", inter as u32),
            TestGgufKv::U32("qwen3moe.attention.head_count", 2),
            TestGgufKv::U32("qwen3moe.attention.head_count_kv", 1),
            TestGgufKv::U32("qwen3moe.attention.key_length", 16),
            TestGgufKv::U32("qwen3moe.context_length", 64),
            TestGgufKv::F32("qwen3moe.rope.freq_base", 10_000.0),
            TestGgufKv::F32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6),
            TestGgufKv::U32("qwen3moe.expert_count", num_experts as u32),
            TestGgufKv::U32("qwen3moe.expert_used_count", top_k as u32),
            TestGgufKv::Bool("qwen3moe.expert_weights_norm", true),
            TestGgufKv::U32("qwen3moe.expert_shared_count", 1),
            TestGgufKv::U32("qwen3moe.expert_shared_feed_forward_length", inter as u32),
            TestGgufKv::U32("gpt-oss.block_count", 2),
            TestGgufKv::U32("gpt-oss.embedding_length", h as u32),
            TestGgufKv::U32("gpt-oss.feed_forward_length", inter as u32),
            TestGgufKv::U32("gpt-oss.expert_feed_forward_length", inter as u32),
            TestGgufKv::U32("gpt-oss.attention.head_count", 2),
            TestGgufKv::U32("gpt-oss.attention.head_count_kv", 1),
            TestGgufKv::U32("gpt-oss.attention.key_length", 16),
            TestGgufKv::U32("gpt-oss.context_length", 64),
            TestGgufKv::F32("gpt-oss.rope.freq_base", 10_000.0),
            TestGgufKv::F32("gpt-oss.attention.layer_norm_rms_epsilon", 1e-6),
            TestGgufKv::U32("gpt-oss.expert_count", num_experts as u32),
            TestGgufKv::U32("gpt-oss.expert_used_count", top_k as u32),
            TestGgufKv::Bool("gpt-oss.expert_weights_norm", true),
            TestGgufKv::StrArray("tokenizer.ggml.tokens", tokens),
            TestGgufKv::U32("tokenizer.ggml.eos_token_id", 15),
        ];
        if is_gpt_oss {
            kvs.push(TestGgufKv::F32("gpt-oss.swiglu_limit", 7.0));
        }

        // Token embeddings: group A (0..4) positive in coords 0..16; group B (4..vocab) positive in coords 16..32
        // so router cleanly routes group A to experts [0, 1] and group B to experts [2, 3]!
        let mut embed = vec![0.0f32; vocab * h];
        for r in 0..vocab {
            for c in 0..h {
                let base = if r < 4 {
                    if c < 16 { 0.35 } else { -0.35 }
                } else if c < 16 {
                    -0.35
                } else {
                    0.35
                };
                let jitter = (((r * 7 + c * 11) % 9) as f32 - 4.0) * 0.01;
                embed[r * h + c] = base + jitter;
            }
        }
        let ones_h = vec![1.0f32; h];

        let make_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i * 13 + seed * 5) % 19) as f32 - 9.0) * 0.015)
                .collect()
        };

        let make_router = |layer: usize| -> Vec<f32> {
            let mut w = vec![0.0f32; num_experts * h];
            for e in 0..num_experts {
                for c in 0..h {
                    let sign = if e < 2 {
                        if c < 16 { 0.4 } else { -0.4 }
                    } else if c < 16 {
                        -0.4
                    } else {
                        0.4
                    };
                    let tie_break = (e as f32) * 0.02 + ((layer + c) % 3) as f32 * 0.003;
                    w[e * h + c] = sign + tie_break;
                }
            }
            w
        };

        let build_layer_tensors = |layer: usize| -> Vec<TestGgufTensor> {
            let mut ts = vec![
                f32_tensor(format!("blk.{layer}.attn_norm.weight"), vec![h as u64], &ones_h),
                f32_tensor(format!("blk.{layer}.ffn_norm.weight"), vec![h as u64], &ones_h),
                f32_tensor(
                    format!("blk.{layer}.attn_q.weight"),
                    vec![h as u64, h as u64],
                    &make_mat(h, h, layer * 10 + 1),
                ),
                f32_tensor(
                    format!("blk.{layer}.attn_k.weight"),
                    vec![h as u64, 16],
                    &make_mat(16, h, layer * 10 + 2),
                ),
                f32_tensor(
                    format!("blk.{layer}.attn_v.weight"),
                    vec![h as u64, 16],
                    &make_mat(16, h, layer * 10 + 3),
                ),
                f32_tensor(
                    format!("blk.{layer}.attn_output.weight"),
                    vec![h as u64, h as u64],
                    &make_mat(h, h, layer * 10 + 4),
                ),
                f32_tensor(
                    format!("blk.{layer}.ffn_gate_inp.weight"),
                    vec![h as u64, num_experts as u64],
                    &make_router(layer),
                ),
                mxfp4_3d_expert_tensor(
                    format!("blk.{layer}.ffn_gate_exps.weight"),
                    h,
                    inter,
                    num_experts,
                    layer * 20 + 1,
                ),
                mxfp4_3d_expert_tensor(
                    format!("blk.{layer}.ffn_up_exps.weight"),
                    h,
                    inter,
                    num_experts,
                    layer * 20 + 2,
                ),
                mxfp4_3d_expert_tensor(
                    format!("blk.{layer}.ffn_down_exps.weight"),
                    inter,
                    h,
                    num_experts,
                    layer * 20 + 3,
                ),
            ];
            if !is_gpt_oss {
                ts.push(f32_tensor(
                    format!("blk.{layer}.ffn_gate_shexp.weight"),
                    vec![h as u64, inter as u64],
                    &make_mat(inter, h, layer * 10 + 5),
                ));
                ts.push(f32_tensor(
                    format!("blk.{layer}.ffn_up_shexp.weight"),
                    vec![h as u64, inter as u64],
                    &make_mat(inter, h, layer * 10 + 6),
                ));
                ts.push(f32_tensor(
                    format!("blk.{layer}.ffn_down_shexp.weight"),
                    vec![inter as u64, h as u64],
                    &make_mat(h, inter, layer * 10 + 7),
                ));
                ts.push(f32_tensor(
                    format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
                    vec![h as u64, 1],
                    &make_mat(1, h, layer * 10 + 8),
                ));
            }
            if with_expert_biases {
                let gb: Vec<f32> = (0..num_experts * inter)
                    .map(|i| ((i % 7) as f32 - 3.0) * 0.04)
                    .collect();
                let ub: Vec<f32> = (0..num_experts * inter)
                    .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
                    .collect();
                let db: Vec<f32> = (0..num_experts * h)
                    .map(|i| ((i % 9) as f32 - 4.0) * 0.03)
                    .collect();
                ts.push(f32_tensor(
                    format!("blk.{layer}.ffn_gate_exps.bias"),
                    vec![inter as u64, num_experts as u64],
                    &gb,
                ));
                ts.push(f32_tensor(
                    format!("blk.{layer}.ffn_up_exps.bias"),
                    vec![inter as u64, num_experts as u64],
                    &ub,
                ));
                ts.push(f32_tensor(
                    format!("blk.{layer}.ffn_down_exps.bias"),
                    vec![h as u64, num_experts as u64],
                    &db,
                ));
            }
            ts
        };

        let mut shard0 = vec![
            f32_tensor("token_embd.weight", vec![h as u64, vocab as u64], &embed),
            f32_tensor("output_norm.weight", vec![h as u64], &ones_h),
        ];
        shard0.extend(build_layer_tensors(0));
        let shard1 = build_layer_tensors(1);

        write_test_gguf_shard(&dir.join("model-00001-of-00002.gguf"), &kvs, &shard0)?;
        write_test_gguf_shard(&dir.join("model-00002-of-00002.gguf"), &[], &shard1)?;
        Ok(())
    }

    fn make_spec(dir: &Path) -> ModelSpec {
        ModelSpec {
            id: "synthetic-gguf-moe".to_owned(),
            aliases: Vec::new(),
            path: dir.to_string_lossy().into_owned(),
            task: Default::default(),
            quantization: QuantizationMode::GgufNative,
            kv_cache_dtype: Default::default(),
            residency: Default::default(),
            max_context_len: 64,
            sla_min_kv_tokens: 64,
            sla_target_tpot_ms: 35,
            hard_fuse_tpot_ms: 500,
            mtp_steps: "auto".to_owned(),
            default_dimensions: None,
            idle_unload_secs: None,
            mm_max_images_per_req: None,
            mm_max_pixels: None,
            defaults: Default::default(),
        }
    }

    #[test]
    fn degraded_nvme_gguf_3d_moe_matches_eager_ram_within_budget_and_caches_repeats()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        write_synthetic_multilayer_3d_gguf_moe(tmp.path(), "qwen3moe", false)?;
        let arch = ModelArchConfig::from_model_dir(tmp.path())?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let spec = make_spec(tmp.path());

        let mut eager_placement = solve_placement(dev.info(), &HardwareConfig::default(), &spec, &arch);
        eager_placement.tier = PlacementTier::DegradedRam;
        eager_placement.resolved_quantization = QuantizationMode::GgufNative;
        let eager_model = CausalLmModel::load_with_placement(
            &dev,
            tmp.path(),
            None,
            arch.clone(),
            &spec,
            eager_placement,
            Some(64),
        )?;
        assert!(!eager_model.has_nvme_paged_experts());

        // 1 MXFP4 expert = 3 * 32 * 17 = 1632 bytes; 8 experts total = 13056 bytes.
        // Set RAM expert budget = 4 * 1632 + 64 = 6592 bytes (fits 4 experts, < 8 total experts!).
        let ram_budget = 4 * 1632 + 64;
        let mut nvme_placement = solve_placement(dev.info(), &HardwareConfig::default(), &spec, &arch);
        nvme_placement.tier = PlacementTier::DegradedNvme;
        nvme_placement.resolved_quantization = QuantizationMode::GgufNative;
        nvme_placement.pinned_moe_budget_bytes = ram_budget as u64;
        nvme_placement.residency.pinned_ram_bytes = ram_budget as u64;
        if let Some(plan) = nvme_placement.expert_prefetch_plan.as_mut() {
            plan.lru_cache_budget_bytes = ram_budget as u64;
        }

        let nvme_model = CausalLmModel::load_with_placement(
            &dev,
            tmp.path(),
            None,
            arch,
            &spec,
            nvme_placement,
            Some(64),
        )?;
        assert_eq!(nvme_model.placement_tier(), PlacementTier::DegradedNvme);
        assert!(nvme_model.has_nvme_paged_experts());
        assert!(nvme_model.is_nvme_direct_io_active());
        assert_eq!(nvme_model.nvme_expert_ram_budget_bytes(), Some(ram_budget));
        assert_eq!(nvme_model.nvme_expert_ram_used_bytes(), Some(0));

        // Step 1: cold decode step for token 0 (routes to 4 experts across 2 layers)
        let mut eager_kv = eager_model.allocate_kv_state(16, true);
        let mut eager_gdn = eager_model.allocate_gdn_states(true);
        let mut eager_scratch = DecodeScratch::allocate(&eager_model.arch, &eager_model.layers);
        let mut eager_logits = vec![0.0f32; eager_model.arch.vocab_size];
        eager_model.forward_token(
            0,
            0,
            &mut eager_kv,
            &mut eager_gdn,
            &mut eager_scratch,
            Some(&mut eager_logits),
        )?;

        let mut nvme_kv = nvme_model.allocate_kv_state(16, true);
        let mut nvme_gdn = nvme_model.allocate_gdn_states(true);
        let mut nvme_scratch = DecodeScratch::allocate(&nvme_model.arch, &nvme_model.layers);
        let mut nvme_logits = vec![0.0f32; nvme_model.arch.vocab_size];
        nvme_model.forward_token(
            0,
            0,
            &mut nvme_kv,
            &mut nvme_gdn,
            &mut nvme_scratch,
            Some(&mut nvme_logits),
        )?;

        for (a, b) in eager_logits.iter().zip(nvme_logits.iter()) {
            assert!((a - b).abs() < 1e-4, "cold logits diff: eager={a} vs nvme={b}");
        }
        let s1 = nvme_model
            .nvme_expert_pool_stats()
            .ok_or("missing nvme pool stats")?;
        assert!(s1.tier3_nvme_reads >= 4);
        assert!(s1.nvme_bytes_read > 0);
        let phys_after_s1 = s1
            .storage_stats
            .ok_or("missing Direct-IO storage_stats")?
            .physical_bytes_read;
        assert!(phys_after_s1 > 0);
        let used_s1 = nvme_model
            .nvme_expert_ram_used_bytes()
            .ok_or("missing ram_used_bytes")?;
        assert!(used_s1 <= ram_budget, "used {used_s1} > budget {ram_budget}");

        // Step 2: repeat token 0 on a fresh KV state -> MUST hit RAM cache with ZERO new Direct-IO reads!
        let mut nvme_kv_rep = nvme_model.allocate_kv_state(16, true);
        let mut nvme_gdn_rep = nvme_model.allocate_gdn_states(true);
        let mut nvme_logits_rep = vec![0.0f32; nvme_model.arch.vocab_size];
        nvme_model.forward_token(
            0,
            0,
            &mut nvme_kv_rep,
            &mut nvme_gdn_rep,
            &mut nvme_scratch,
            Some(&mut nvme_logits_rep),
        )?;
        for (a, b) in eager_logits.iter().zip(nvme_logits_rep.iter()) {
            assert!((a - b).abs() < 1e-4, "repeat logits diff: eager={a} vs nvme={b}");
        }
        let s2 = nvme_model
            .nvme_expert_pool_stats()
            .ok_or("missing nvme pool stats")?;
        assert_eq!(s2.tier3_nvme_reads, s1.tier3_nvme_reads);
        assert!(s2.tier2_hits >= s1.tier2_hits + 4);
        assert_eq!(
            s2.storage_stats
                .ok_or("missing storage_stats")?
                .physical_bytes_read,
            phys_after_s1
        );

        // Step 3: token 5 activates the OTHER 4 experts -> triggers cold Direct-IO reads + LRU eviction strictly within budget!
        let mut eager_logits_2 = vec![0.0f32; eager_model.arch.vocab_size];
        eager_model.forward_token(
            5,
            1,
            &mut eager_kv,
            &mut eager_gdn,
            &mut eager_scratch,
            Some(&mut eager_logits_2),
        )?;
        let mut nvme_logits_2 = vec![0.0f32; nvme_model.arch.vocab_size];
        nvme_model.forward_token(
            5,
            1,
            &mut nvme_kv,
            &mut nvme_gdn,
            &mut nvme_scratch,
            Some(&mut nvme_logits_2),
        )?;
        for (a, b) in eager_logits_2.iter().zip(nvme_logits_2.iter()) {
            assert!((a - b).abs() < 1e-4, "evicted step logits diff: eager={a} vs nvme={b}");
        }
        let s3 = nvme_model
            .nvme_expert_pool_stats()
            .ok_or("missing nvme pool stats")?;
        assert!(s3.tier3_nvme_reads > s2.tier3_nvme_reads);
        assert!(s3.nvme_bytes_read > s2.nvme_bytes_read);
        let used_s3 = nvme_model
            .nvme_expert_ram_used_bytes()
            .ok_or("missing ram_used_bytes")?;
        assert!(used_s3 <= ram_budget, "used {used_s3} > budget {ram_budget}");

        // Step 4: verify end-to-end generate_chat parity too
        let radix = RadixPrefixCache::new(dev.clone(), 16, None);
        let cancel = Arc::new(AtomicBool::new(false));
        let env = EngineSubmitEnvelope::default();
        let params = SamplingParams {
            max_tokens: 3,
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
        let eager_out = eager_model.generate_chat(&dev, &radix, &req, |_| {})?;
        let nvme_out = nvme_model.generate_chat(&dev, &radix, &req, |_| {})?;
        assert_eq!(eager_out.text, nvme_out.text);
        Ok(())
    }

    #[test]
    fn degraded_nvme_gguf_gpt_oss_3d_moe_with_biases_matches_eager_ram()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        write_synthetic_multilayer_3d_gguf_moe(tmp.path(), "gpt-oss", true)?;
        let arch = ModelArchConfig::from_model_dir(tmp.path())?;
        assert!(arch.is_gpt_oss);
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let spec = make_spec(tmp.path());

        let mut eager_placement = solve_placement(dev.info(), &HardwareConfig::default(), &spec, &arch);
        eager_placement.tier = PlacementTier::DegradedRam;
        eager_placement.resolved_quantization = QuantizationMode::GgufNative;
        let eager_model = CausalLmModel::load_with_placement(
            &dev,
            tmp.path(),
            None,
            arch.clone(),
            &spec,
            eager_placement,
            Some(64),
        )?;

        // Budget smaller than a single layer's top_k=2 experts (fits only 1 expert = 1632B)!
        let tiny_budget = 1700usize;
        let mut nvme_placement = solve_placement(dev.info(), &HardwareConfig::default(), &spec, &arch);
        nvme_placement.tier = PlacementTier::DegradedNvme;
        nvme_placement.resolved_quantization = QuantizationMode::GgufNative;
        nvme_placement.pinned_moe_budget_bytes = tiny_budget as u64;
        nvme_placement.residency.pinned_ram_bytes = tiny_budget as u64;
        if let Some(plan) = nvme_placement.expert_prefetch_plan.as_mut() {
            plan.lru_cache_budget_bytes = tiny_budget as u64;
        }
        let nvme_model = CausalLmModel::load_with_placement(
            &dev,
            tmp.path(),
            None,
            arch,
            &spec,
            nvme_placement,
            Some(64),
        )?;
        assert!(nvme_model.is_nvme_direct_io_active());

        let mut eager_kv = eager_model.allocate_kv_state(8, true);
        let mut eager_gdn = eager_model.allocate_gdn_states(true);
        let mut eager_scratch = DecodeScratch::allocate(&eager_model.arch, &eager_model.layers);
        let mut eager_logits = vec![0.0f32; eager_model.arch.vocab_size];

        let mut nvme_kv = nvme_model.allocate_kv_state(8, true);
        let mut nvme_gdn = nvme_model.allocate_gdn_states(true);
        let mut nvme_scratch = DecodeScratch::allocate(&nvme_model.arch, &nvme_model.layers);
        let mut nvme_logits = vec![0.0f32; nvme_model.arch.vocab_size];

        for (pos, tok) in [0u32, 6u32].into_iter().enumerate() {
            eager_model.forward_token(
                tok,
                pos,
                &mut eager_kv,
                &mut eager_gdn,
                &mut eager_scratch,
                Some(&mut eager_logits),
            )?;
            nvme_model.forward_token(
                tok,
                pos,
                &mut nvme_kv,
                &mut nvme_gdn,
                &mut nvme_scratch,
                Some(&mut nvme_logits),
            )?;
            for (a, b) in eager_logits.iter().zip(nvme_logits.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "gpt-oss biased MoE parity mismatch at pos={pos}: eager={a} vs nvme={b}"
                );
            }
            let used = nvme_model
                .nvme_expert_ram_used_bytes()
                .ok_or("missing ram_used_bytes")?;
            assert!(used <= tiny_budget, "used {used} > tiny_budget {tiny_budget}");
        }
        let calibrated = nvme_model.effective_placement_decision();
        assert!(calibrated.measured_cold_read_bytes > 0);
        assert!(calibrated.measured_hit_rate_ema.is_some());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_degraded_nvme_gpt_oss_3d_moe_builds_external_tiered_graph_and_matches_cpu_logits()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        write_synthetic_multilayer_3d_gguf_moe(tmp.path(), "gpt-oss", true)?;
        let arch = ModelArchConfig::from_model_dir(tmp.path())?;
        assert!(arch.is_gpt_oss);

        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        if auto_dev.backend() != AccelBackend::Metal {
            return Ok(());
        }

        let mut spec = make_spec(tmp.path());
        spec.quantization = QuantizationMode::W8HadamardAuto;

        let make_nvme_placement = |dev: &HalDevice| {
            let mut p = solve_placement(dev.info(), &HardwareConfig::default(), &spec, &arch);
            p.tier = PlacementTier::DegradedNvme;
            p.resolved_quantization = QuantizationMode::W8HadamardAuto;
            p
        };

        let cpu_placement = make_nvme_placement(&cpu_dev);
        let metal_placement = make_nvme_placement(&auto_dev);

        let cpu_model = CausalLmModel::load_with_placement(
            &cpu_dev,
            tmp.path(),
            None,
            arch.clone(),
            &spec,
            cpu_placement,
            Some(64),
        )?;
        assert!(cpu_model.metal_graph().is_none());

        let metal_model = CausalLmModel::load_with_placement(
            &auto_dev,
            tmp.path(),
            None,
            arch,
            &spec,
            metal_placement,
            Some(64),
        )?;
        assert!(metal_model.has_nvme_paged_experts());
        assert!(metal_model.is_nvme_direct_io_active());
        let graph = metal_model
            .metal_graph()
            .ok_or("expected MetalCausalGraph for DegradedNvme MoE on Apple Silicon Metal")?;
        assert!(graph.supports_external_moe());

        let mut cpu_kv = cpu_model.allocate_kv_state(16, true);
        let mut cpu_gdn = cpu_model.allocate_gdn_states(true);
        let mut cpu_scratch = DecodeScratch::allocate(&cpu_model.arch, &cpu_model.layers);
        let mut cpu_logits = vec![0.0f32; cpu_model.arch.vocab_size];
        let mut metal_logits = vec![0.0f32; metal_model.arch.vocab_size];

        for (pos, tok) in [0u32, 6u32].into_iter().enumerate() {
            cpu_model.forward_token(
                tok,
                pos,
                &mut cpu_kv,
                &mut cpu_gdn,
                &mut cpu_scratch,
                Some(&mut cpu_logits),
            )?;
            graph.prefill_tokens(&[tok], pos, Some(&mut metal_logits))?;
            for (idx, (a, b)) in cpu_logits.iter().zip(metal_logits.iter()).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "non-finite logit at pos={pos} idx={idx}");
                assert!(
                    (a - b).abs() < 2e-2,
                    "Metal external tiered MoE logits mismatch at pos={pos} idx={idx}: cpu={a} vs metal={b}"
                );
            }
        }
        let stats = metal_model
            .nvme_expert_pool_stats()
            .ok_or("missing Metal nvme pool stats")?;
        assert!(stats.tier3_nvme_reads > 0);
        Ok(())
    }

    #[test]
    fn weight_fingerprint_detects_middle_layer_and_nvme_paged_disk_mutations()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::io::{Read, Seek, SeekFrom, Write};

        // 1. 4-layer dense Safetensors model: mutate layer 1 (not in [0, 4/2=2, 3]).
        let tmp_dense = tempfile::tempdir()?;
        let d_dir = tmp_dense.path();
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(d_dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [{"id": 15, "content": "<|im_end|>", "special": true}],
            "model": {"type": "BPE", "vocab": {"h": 0, "<|im_end|>": 15}, "merges": []}
        }"#;
        std::fs::write(d_dir.join("tokenizer.json"), tok)?;

        let build_dense_tensors = |l1_delta: f32| -> Vec<(String, Vec<usize>, Vec<f32>)> {
            let ones_16 = vec![1.0f32; 16];
            let ones_8 = vec![1.0f32; 8];
            let mat16 = vec![0.02f32; 16 * 16];
            let kv = vec![0.02f32; 8 * 16];
            let up = vec![0.02f32; 32 * 16];
            let dn = vec![0.02f32; 16 * 32];
            let mut ts = vec![
                ("model.embed_tokens.weight".to_owned(), vec![16, 16], mat16.clone()),
                ("model.norm.weight".to_owned(), vec![16], ones_16.clone()),
            ];
            for l in 0..4 {
                let mut q = mat16.clone();
                if l == 1 {
                    q[0] += l1_delta;
                }
                ts.push((format!("model.layers.{l}.input_layernorm.weight"), vec![16], ones_16.clone()));
                ts.push((format!("model.layers.{l}.self_attn.q_proj.weight"), vec![16, 16], q));
                ts.push((format!("model.layers.{l}.self_attn.k_proj.weight"), vec![8, 16], kv.clone()));
                ts.push((format!("model.layers.{l}.self_attn.v_proj.weight"), vec![8, 16], kv.clone()));
                ts.push((format!("model.layers.{l}.self_attn.o_proj.weight"), vec![16, 16], mat16.clone()));
                ts.push((format!("model.layers.{l}.self_attn.q_norm.weight"), vec![8], ones_8.clone()));
                ts.push((format!("model.layers.{l}.self_attn.k_norm.weight"), vec![8], ones_8.clone()));
                ts.push((format!("model.layers.{l}.post_attention_layernorm.weight"), vec![16], ones_16.clone()));
                ts.push((format!("model.layers.{l}.mlp.gate_proj.weight"), vec![32, 16], up.clone()));
                ts.push((format!("model.layers.{l}.mlp.up_proj.weight"), vec![32, 16], up.clone()));
                ts.push((format!("model.layers.{l}.mlp.down_proj.weight"), vec![16, 32], dn.clone()));
            }
            ts
        };
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch4 = ModelArchConfig::from_model_dir(d_dir)?;
        let t_base = build_dense_tensors(0.0);
        let b_base: Vec<(&str, Vec<usize>, Vec<f32>)> =
            t_base.iter().map(|(n, s, d)| (n.as_str(), s.clone(), d.clone())).collect();
        crate::runtime::causal_lm::tests::write_safetensors(&d_dir.join("model.safetensors"), &b_base)?;
        let m1 = CausalLmModel::load_with_quant(&cpu_dev, "fp4".to_owned(), d_dir, None, arch4.clone(), QuantizationMode::Float)?;

        let t_mut = build_dense_tensors(0.5);
        let b_mut: Vec<(&str, Vec<usize>, Vec<f32>)> =
            t_mut.iter().map(|(n, s, d)| (n.as_str(), s.clone(), d.clone())).collect();
        crate::runtime::causal_lm::tests::write_safetensors(&d_dir.join("model.safetensors"), &b_mut)?;
        let m2 = CausalLmModel::load_with_quant(&cpu_dev, "fp4".to_owned(), d_dir, None, arch4, QuantizationMode::Float)?;
        assert_ne!(
            m1.weight_fingerprint(),
            m2.weight_fingerprint(),
            "middle layer 1 mutation must change weight_fingerprint"
        );

        // 2. NvmePaged multi-shard GGUF MoE: mutate real paged expert bytes on disk in shard 2.
        let tmp_nvme = tempfile::tempdir()?;
        write_synthetic_multilayer_3d_gguf_moe(tmp_nvme.path(), "qwen3moe", false)?;
        let arch_moe = ModelArchConfig::from_model_dir(tmp_nvme.path())?;
        let spec_moe = make_spec(tmp_nvme.path());
        let mut p_nvme = solve_placement(cpu_dev.info(), &HardwareConfig::default(), &spec_moe, &arch_moe);
        p_nvme.tier = PlacementTier::DegradedNvme;
        p_nvme.resolved_quantization = QuantizationMode::GgufNative;
        p_nvme.pinned_moe_budget_bytes = 6592;
        p_nvme.residency.pinned_ram_bytes = 6592;
        let nv1 = CausalLmModel::load_with_placement(
            &cpu_dev,
            tmp_nvme.path(),
            None,
            arch_moe.clone(),
            &spec_moe,
            p_nvme.clone(),
            Some(64),
        )?;
        assert!(nv1.has_nvme_paged_experts());

        let gguf = crate::loader::gguf::GgufStore::open_dir_or_file(tmp_nvme.path())?;
        let span = gguf
            .shard_file_span_3d_expert("blk.1.ffn_gate_exps.weight", 2)
            .ok_or("missing blk.1.ffn_gate_exps.weight expert 2 span")?;
        drop(gguf);
        let mut f = std::fs::OpenOptions::new().read(true).write(true).open(&span.shard_path)?;
        let mut b = [0u8; 1];
        f.seek(SeekFrom::Start(span.file_offset + 2))?;
        f.read_exact(&mut b)?;
        b[0] ^= 0x55;
        f.seek(SeekFrom::Start(span.file_offset + 2))?;
        f.write_all(&b)?;
        f.sync_all()?;
        drop(f);

        let nv2 = CausalLmModel::load_with_placement(
            &cpu_dev,
            tmp_nvme.path(),
            None,
            arch_moe,
            &spec_moe,
            p_nvme,
            Some(64),
        )?;
        assert_ne!(
            nv1.weight_fingerprint(),
            nv2.weight_fingerprint(),
            "NvmePaged expert disk byte mutation must change weight_fingerprint"
        );
        Ok(())
    }
}
