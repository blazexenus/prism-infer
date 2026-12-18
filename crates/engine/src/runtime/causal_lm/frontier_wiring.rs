//! Phase 2C Frontier Primitive Wiring (`MLA+DSA/CSA`, `Mamba-2`, `mHC`, `Engram`, `DSpark`, `QSA`, `NoPE/iRoPE`, `Sinks`).

mod exec;
mod shadow;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use prism_hal::HalDevice;
use prism_protocol::{AccelBackend, ModelSpec, QuantizationMode};

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::placement::solver::PlacementDecision;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::frontier::{
    DSparkBlockDrafter, DSparkState, EngramLayer, EngramRequestState, MhcResidualBlock,
};
use crate::runtime::mamba2::Mamba2Scratch;
use crate::runtime::mla::dsa::DsaIndexerCache;
use crate::runtime::mla::MlaLatentCache;

use super::qwen4::{QsaIndexerState, Qwen4QsaIndexer};
use super::types::{CausalLayer, LayerAttention};

pub(super) use self::exec::{
    attend_full_attn_row, collapse_mhc_streams, FrontierPrefillInput, FullAttnRowParams,
    QsaSelectArgs,
};
pub(super) use self::shadow::FrontierRequestShadow;
use self::shadow::{lock_unpoison, Mamba2ReqEntry, MlaReqEntry};

const DEFAULT_DSPARK_CONFIDENCE_THRESHOLD: f32 = 0.35;

/// Optional `mHC` residual wrappers for a transformer/hybrid layer.
pub(super) struct MhcLayerSlot {
    pub(super) layer: Option<MhcResidualBlock>,
    pub(super) attn: Option<MhcResidualBlock>,
    pub(super) mlp: Option<MhcResidualBlock>,
}

impl MhcLayerSlot {
    fn has_any(&self) -> bool {
        self.layer.is_some() || self.attn.is_some() || self.mlp.is_some()
    }
}

/// Model-wide frontier blocks (`mHC`, `Engram`, `DSpark`) and per-request state maps (`MLA`, `Mamba-2`, `QSA`, `Engram`).
pub(super) struct FrontierRuntimeState {
    next_req_id: AtomicU64,
    pub(super) mhc_streams: usize,
    pub(super) mhc_blocks: Vec<MhcLayerSlot>,
    pub(super) engram_layers: Vec<Option<EngramLayer>>,
    pub(super) dspark_drafter: Option<DSparkBlockDrafter>,
    mla_caches: Mutex<HashMap<u64, MlaReqEntry>>,
    mamba2_states: Mutex<HashMap<u64, Mamba2ReqEntry>>,
    qsa_states: Mutex<HashMap<u64, Vec<Option<QsaIndexerState>>>>,
    engram_states: Mutex<HashMap<u64, Vec<Option<EngramRequestState>>>>,
    dspark_states: Mutex<HashMap<u64, DSparkState>>,
}

impl FrontierRuntimeState {
    pub(super) fn load_from_store(
        store: &SafeTensorsStore,
        device: &HalDevice,
        arch: &ModelArchConfig,
        prefix: &str,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        let mut mhc_blocks = Vec::new();
        if arch.mhc_streams > 1 {
            mhc_blocks.reserve(arch.num_hidden_layers);
            for idx in 0..arch.num_hidden_layers {
                let p = format!("{prefix}layers.{idx}");
                let layer = try_load_mhc_candidates(
                    store,
                    device,
                    arch,
                    &[format!("{p}.mhc"), format!("blk.{idx}.mhc")],
                    quant,
                )?;
                let attn = try_load_mhc_candidates(
                    store,
                    device,
                    arch,
                    &[format!("{p}.attn_mhc"), format!("blk.{idx}.attn_mhc")],
                    quant,
                )?;
                let mlp = try_load_mhc_candidates(
                    store,
                    device,
                    arch,
                    &[format!("{p}.mlp_mhc"), format!("blk.{idx}.mlp_mhc")],
                    quant,
                )?;
                mhc_blocks.push(MhcLayerSlot { layer, attn, mlp });
            }
        }

        let mut engram_layers = Vec::new();
        if !arch.engram_layer_ids.is_empty() {
            engram_layers.reserve(arch.num_hidden_layers);
            for idx in 0..arch.num_hidden_layers {
                let loaded = if arch.engram_layer_ids.contains(&idx) {
                    let p = format!("{prefix}layers.{idx}");
                    match EngramLayer::try_load(store, device, arch, idx, &p, quant)? {
                        Some(l) => Some(l),
                        None => EngramLayer::try_load(
                            store,
                            device,
                            arch,
                            idx,
                            &format!("blk.{idx}"),
                            quant,
                        )?,
                    }
                } else {
                    None
                };
                engram_layers.push(loaded);
            }
        }

        let mut dspark_drafter = None;
        if arch.dspark_block_size > 0 {
            for cand in [
                format!("{prefix}dspark"),
                "model.dspark".to_owned(),
                "dspark".to_owned(),
            ] {
                if let Some(d) = DSparkBlockDrafter::try_load(
                    store,
                    device,
                    arch,
                    &cand,
                    DEFAULT_DSPARK_CONFIDENCE_THRESHOLD,
                    quant,
                )? {
                    dspark_drafter = Some(d);
                    break;
                }
            }
        }

        Ok(Self {
            next_req_id: AtomicU64::new(1),
            mhc_streams: arch.mhc_streams,
            mhc_blocks,
            engram_layers,
            dspark_drafter,
            mla_caches: Mutex::new(HashMap::new()),
            mamba2_states: Mutex::new(HashMap::new()),
            qsa_states: Mutex::new(HashMap::new()),
            engram_states: Mutex::new(HashMap::new()),
            dspark_states: Mutex::new(HashMap::new()),
        })
    }

    pub(super) fn has_mhc(&self) -> bool {
        self.mhc_streams > 1 && self.mhc_blocks.iter().any(MhcLayerSlot::has_any)
    }

    pub(super) fn has_engram(&self) -> bool {
        self.engram_layers.iter().any(Option::is_some)
    }

    pub(super) fn has_dspark(&self) -> bool {
        self.dspark_drafter.is_some()
    }

    pub(super) fn mhc_layer_slot(&self, layer_idx: usize) -> Option<&MhcLayerSlot> {
        (self.mhc_streams > 1)
            .then(|| self.mhc_blocks.get(layer_idx))
            .flatten()
            .filter(|s| s.has_any())
    }

    pub(super) fn has_request_state(&self, layers: &[CausalLayer]) -> bool {
        self.has_engram()
            || layers.iter().any(|l| match &l.attn {
                LayerAttention::Mla(_) | LayerAttention::Mamba2(_) => true,
                LayerAttention::FullAttn(a) => a.qsa_indexer.is_some(),
                LayerAttention::LinearGdn(_) => false,
            })
    }

    pub(super) fn allocate_request(
        &self,
        layers: &[CausalLayer],
        max_seq: usize,
        no_disk_cache: bool,
    ) -> u64 {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let cap_seq = max_seq.max(1);

        if layers.iter().any(|l| matches!(l.attn, LayerAttention::Mla(_))) {
            let mut mla_vec = Vec::with_capacity(layers.len());
            for l in layers {
                let entry = if let LayerAttention::Mla(mla) = &l.attn {
                    let cfg = mla.block().config();
                    if let Ok(cache) = MlaLatentCache::new(
                        cap_seq,
                        cfg.kv_lora_rank,
                        cfg.qk_rope_head_dim,
                        no_disk_cache,
                    ) {
                        let idx_cache = mla.indexer().and_then(|idx| {
                            DsaIndexerCache::new(
                                cap_seq,
                                idx.config().index_head_dim,
                                no_disk_cache,
                            )
                            .ok()
                        });
                        Some((cache, idx_cache))
                    } else {
                        None
                    }
                } else {
                    None
                };
                mla_vec.push(entry);
            }
            lock_unpoison(&self.mla_caches).insert(req_id, MlaReqEntry { layers: mla_vec });
        }

        if layers.iter().any(|l| matches!(l.attn, LayerAttention::Mamba2(_))) {
            let mut layer_to_slot = Vec::with_capacity(layers.len());
            let mut states = Vec::new();
            let mut scratch = Mamba2Scratch::default();
            for l in layers {
                if let LayerAttention::Mamba2(m) = &l.attn {
                    if let Ok(st) = m.new_state() {
                        layer_to_slot.push(Some(states.len()));
                        states.push(st);
                        scratch = Mamba2Scratch::for_dims(&m.dims);
                    } else {
                        layer_to_slot.push(None);
                    }
                } else {
                    layer_to_slot.push(None);
                }
            }
            lock_unpoison(&self.mamba2_states).insert(
                req_id,
                Mamba2ReqEntry {
                    layer_to_slot,
                    states,
                    scratch,
                },
            );
        }

        if layers
            .iter()
            .any(|l| matches!(&l.attn, LayerAttention::FullAttn(a) if a.qsa_indexer.is_some()))
        {
            let states: Vec<Option<QsaIndexerState>> = layers
                .iter()
                .map(|l| match &l.attn {
                    LayerAttention::FullAttn(a) => {
                        a.qsa_indexer.as_deref().map(Qwen4QsaIndexer::new_state)
                    }
                    _ => None,
                })
                .collect();
            lock_unpoison(&self.qsa_states).insert(req_id, states);
        }

        if self.has_engram() {
            let states: Vec<Option<EngramRequestState>> = self
                .engram_layers
                .iter()
                .map(|opt| opt.as_ref().map(EngramRequestState::new))
                .collect();
            lock_unpoison(&self.engram_states).insert(req_id, states);
        }

        if self.has_dspark() {
            lock_unpoison(&self.dspark_states).insert(req_id, DSparkState::new());
        }

        req_id
    }

    pub(super) fn release_request(&self, req_id: u64, device: &HalDevice, no_disk_cache: bool) {
        if let Some(mut entry) = lock_unpoison(&self.mla_caches).remove(&req_id) {
            for item in &mut entry.layers {
                if let Some((mla_c, idx_c)) = item.as_mut() {
                    mla_c.release(device);
                    if let Some(ic) = idx_c.as_mut() {
                        ic.release(device);
                    }
                }
            }
        }
        if let Some(mut entry) = lock_unpoison(&self.mamba2_states).remove(&req_id) {
            for st in &mut entry.states {
                if no_disk_cache {
                    st.secure_clear(device);
                } else {
                    st.clear();
                }
            }
            if no_disk_cache {
                device.secure_zero_f32(&mut entry.scratch.proj);
                device.secure_zero_f32(&mut entry.scratch.conv_out);
                device.secure_zero_f32(&mut entry.scratch.y);
                device.secure_zero_f32(&mut entry.scratch.norm_out);
            }
        }
        if let Some(mut qsa_vec) = lock_unpoison(&self.qsa_states).remove(&req_id) {
            for st in qsa_vec.iter_mut().flatten() {
                st.clear();
            }
        }
        let _ = lock_unpoison(&self.engram_states).remove(&req_id);
        let _ = lock_unpoison(&self.dspark_states).remove(&req_id);
    }
}

fn try_load_mhc_candidates(
    store: &SafeTensorsStore,
    device: &HalDevice,
    arch: &ModelArchConfig,
    prefixes: &[String],
    quant: QuantizationMode,
) -> Result<Option<MhcResidualBlock>, InferError> {
    for pfx in prefixes {
        if let Some(block) = MhcResidualBlock::try_load(store, device, arch, pfx, quant)? {
            return Ok(Some(block));
        }
    }
    Ok(None)
}

pub(super) fn load_optional_attn_sinks(
    store: &SafeTensorsStore,
    arch: &ModelArchConfig,
    p: &str,
    idx: usize,
) -> Result<Option<Vec<f32>>, InferError> {
    let candidates = [
        format!("{p}.self_attn.sinks"),
        format!("{p}.self_attn.sinks.weight"),
        format!("{p}.self_attn.attn_sinks"),
        format!("{p}.self_attn.attn_sinks.weight"),
        format!("{p}.self_attn.softmax_offset"),
        format!("blk.{idx}.attn_sinks.weight"),
        format!("blk.{idx}.attn_sinks"),
    ];
    for name in candidates {
        if store.contains(&name) {
            let (_, sinks) = store.read_f32(&name)?;
            if sinks.is_empty()
                || (sinks.len() != 1 && sinks.len() != arch.num_attention_heads)
                || sinks.iter().any(|v| !v.is_finite())
            {
                return Err(InferError::InvalidArtifact(format!(
                    "invalid attention sinks '{name}' len={} (expected 1 or num_attention_heads={})",
                    sinks.len(),
                    arch.num_attention_heads
                )));
            }
            return Ok(Some(sinks));
        }
    }
    Ok(None)
}

pub(super) fn try_load_qsa_indexer(
    store: &SafeTensorsStore,
    device: &HalDevice,
    arch: &ModelArchConfig,
    p: &str,
    quant: QuantizationMode,
) -> Result<Option<Qwen4QsaIndexer>, InferError> {
    if arch.indexer_n_heads == 0 || arch.indexer_budget == 0 {
        return Ok(None);
    }
    Qwen4QsaIndexer::try_load(store, device, arch, p, quant)
}

/// Returns the list of active frontier primitives requiring CPU fallback for `backend`.
pub(crate) fn frontier_cpu_path_reasons(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    frontier: Option<&FrontierRuntimeState>,
    backend: AccelBackend,
) -> Vec<&'static str> {
    let allow_gpu_frontier = matches!(backend, AccelBackend::Cuda | AccelBackend::Metal);
    let mut reasons = Vec::new();
    let has_mla_layer = layers.iter().any(|l| matches!(l.attn, LayerAttention::Mla(_)));
    let has_dsa_layer = layers
        .iter()
        .any(|l| matches!(&l.attn, LayerAttention::Mla(m) if m.indexer().is_some()));
    let has_mamba2_layer = layers.iter().any(|l| matches!(l.attn, LayerAttention::Mamba2(_)));
    let has_qsa_layer = layers
        .iter()
        .any(|l| matches!(&l.attn, LayerAttention::FullAttn(a) if a.qsa_indexer.is_some()));
    let has_sinks_layer = layers
        .iter()
        .any(|l| matches!(&l.attn, LayerAttention::FullAttn(a) if a.attn_sinks.is_some()));

    if arch.is_mla() || has_mla_layer {
        reasons.push("MLA");
    }
    if arch.index_n_heads > 0
        || arch.index_topk > 0
        || !arch.compress_ratios.is_empty()
        || has_dsa_layer
    {
        reasons.push("DSA");
    }
    if !allow_gpu_frontier && ((arch.indexer_n_heads > 0 && arch.indexer_budget > 0) || has_qsa_layer) {
        reasons.push("QSA");
    }
    if (0..arch.num_hidden_layers).any(|idx| arch.is_mamba2_layer(idx)) || has_mamba2_layer {
        reasons.push("Mamba-2");
    }
    if arch.mhc_streams > 1 || frontier.is_some_and(FrontierRuntimeState::has_mhc) {
        reasons.push("mHC");
    }
    if !arch.engram_layer_ids.is_empty() || frontier.is_some_and(FrontierRuntimeState::has_engram) {
        reasons.push("Engram");
    }
    if arch.attn_temperature_tuning {
        reasons.push("iRoPE");
    }
    if !allow_gpu_frontier && (arch.has_attention_sinks || has_sinks_layer) {
        reasons.push("AttnSinks");
    }
    reasons
}

/// Reconciles `placement` so any model forced onto the CPU frontier path honestly reports
/// `active_execution_backend = AccelBackend::Cpu` in runtime and topology views.
pub(crate) fn reconcile_frontier_placement_backend(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    frontier: Option<&FrontierRuntimeState>,
    spec: &ModelSpec,
    placement: &mut PlacementDecision,
) {
    let reasons = frontier_cpu_path_reasons(arch, layers, frontier, placement.active_execution_backend);
    if reasons.is_empty() {
        return;
    }
    placement.reconcile_with_runtime_backend(AccelBackend::Cpu, spec, arch);
    let summary = reasons.join("+");
    let tag = format!("[frontier: CPU execution required ({summary})]");
    if !placement.reason.contains(&tag) {
        if !placement.reason.is_empty() {
            placement.reason.push(' ');
        }
        placement.reason.push_str(&tag);
    }
}

pub(super) fn uses_frontier_cpu_path_arch_for_backend(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    backend: AccelBackend,
) -> bool {
    !frontier_cpu_path_reasons(arch, layers, None, backend).is_empty()
}

#[cfg(test)]
pub(super) fn uses_frontier_cpu_path_arch(arch: &ModelArchConfig, layers: &[CausalLayer]) -> bool {
    uses_frontier_cpu_path_arch_for_backend(arch, layers, AccelBackend::Cpu)
}

pub(super) fn uses_frontier_cpu_path_for_backend(
    arch: &ModelArchConfig,
    layers: &[CausalLayer],
    frontier: &FrontierRuntimeState,
    backend: AccelBackend,
) -> bool {
    !frontier_cpu_path_reasons(arch, layers, Some(frontier), backend).is_empty()
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, QuantizationMode};

    use super::{
        FrontierRuntimeState, uses_frontier_cpu_path_arch, uses_frontier_cpu_path_arch_for_backend,
        uses_frontier_cpu_path_for_backend,
    };
    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::types::{
        CausalLayer, DenseMlp, FullAttnLayer, LayerAttention, MlpBlock,
    };
    use crate::runtime::linear::LinearLayer;

    #[test]
    fn nope_without_irope_or_sinks_stays_on_gpu_graph_while_llama4_stays_on_cpu()
    -> Result<(), Box<dyn std::error::Error>> {
        let smollm3 = ModelArchConfig::from_json_str(
            r#"{
                "model_type": "smollm3",
                "vocab_size": 128256,
                "hidden_size": 2048,
                "num_hidden_layers": 8,
                "num_attention_heads": 16,
                "no_rope_layers": [1, 1, 1, 0, 1, 1, 1, 0]
            }"#,
        )?;
        assert!(!uses_frontier_cpu_path_arch(&smollm3, &[]));

        let llama4 = ModelArchConfig::from_json_str(
            r#"{
                "model_type": "llama4",
                "text_config": {
                    "model_type": "llama4_text",
                    "vocab_size": 202048,
                    "hidden_size": 5120,
                    "num_hidden_layers": 8,
                    "num_attention_heads": 40,
                    "num_key_value_heads": 8,
                    "no_rope_layer_interval": 4,
                    "attn_temperature_tuning": true,
                    "floor_scale": 8192,
                    "attn_scale": 0.1
                }
            }"#,
        )?;
        assert!(uses_frontier_cpu_path_arch(&llama4, &[]));
        Ok(())
    }

    #[test]
    fn attn_sinks_bypasses_cpu_path_on_cuda_and_metal_backends()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut arch = ModelArchConfig::from_json_str(
            r#"{
                "model_type": "gpt_oss",
                "vocab_size": 16,
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8
            }"#,
        )?;
        arch.has_attention_sinks = true;
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let frontier = FrontierRuntimeState {
            next_req_id: std::sync::atomic::AtomicU64::new(1),
            mhc_streams: 0,
            mhc_blocks: Vec::new(),
            engram_layers: Vec::new(),
            dspark_drafter: None,
            mla_caches: std::sync::Mutex::new(std::collections::HashMap::new()),
            mamba2_states: std::sync::Mutex::new(std::collections::HashMap::new()),
            qsa_states: std::sync::Mutex::new(std::collections::HashMap::new()),
            engram_states: std::sync::Mutex::new(std::collections::HashMap::new()),
            dspark_states: std::sync::Mutex::new(std::collections::HashMap::new()),
        };
        let stub = LinearLayer::from_f32(&cpu_dev, 16, 16, vec![0.0; 256], None, QuantizationMode::Float)?;
        let layer = CausalLayer {
            input_norm: vec![1.0; 16],
            attn: LayerAttention::FullAttn(FullAttnLayer {
                num_kv_heads: 1,
                head_dim: 8,
                rotary_dim: 8,
                rope_theta: 10_000.0,
                rope_scale: 1.0,
                is_sliding: false,
                sliding_window: None,
                attn_output_gate: false,
                is_nope: false,
                attn_sinks: Some(vec![0.1, -0.2]),
                qsa_indexer: None,
                kv_source_layer: None,
                q_proj: LinearLayer::from_f32(&cpu_dev, 16, 16, vec![0.0; 256], None, QuantizationMode::Float)?,
                k_proj: None,
                v_proj: None,
                o_proj: stub,
                q_norm: None,
                k_norm: None,
            }),
            post_attn_norm: vec![1.0; 16],
            attn_post_norm: None,
            mlp_post_norm: None,
            gemma4_ple: None,
            layer_scalar: 1.0,
            skip_mlp: false,
            mlp: MlpBlock::Dense(DenseMlp {
                gate_proj: LinearLayer::from_f32(&cpu_dev, 16, 16, vec![0.0; 256], None, QuantizationMode::Float)?,
                up_proj: LinearLayer::from_f32(&cpu_dev, 16, 16, vec![0.0; 256], None, QuantizationMode::Float)?,
                down_proj: LinearLayer::from_f32(&cpu_dev, 16, 16, vec![0.0; 256], None, QuantizationMode::Float)?,
            }),
        };
        let layers = [layer];
        assert!(!uses_frontier_cpu_path_for_backend(
            &arch,
            &layers,
            &frontier,
            AccelBackend::Cuda,
        ));
        assert!(!uses_frontier_cpu_path_for_backend(
            &arch,
            &layers,
            &frontier,
            AccelBackend::Metal,
        ));
        assert!(uses_frontier_cpu_path_for_backend(
            &arch,
            &layers,
            &frontier,
            AccelBackend::Vulkan,
        ));
        assert!(uses_frontier_cpu_path_for_backend(
            &arch,
            &layers,
            &frontier,
            AccelBackend::Cpu,
        ));
        assert!(uses_frontier_cpu_path_arch(&arch, &layers));
        Ok(())
    }

    #[test]
    fn frontier_cpu_path_models_report_cpu_execution_backend_honestly()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_protocol::{
            HardwareConfig, KvCacheDtype, ModelSpec, ModelTaskKind, ResidencyMode,
        };

        use super::reconcile_frontier_placement_backend;
        use crate::placement::solver::solve_placement;

        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let cases: &[(&str, &str)] = &[
            (
                "MLA",
                r#"{"model_type":"deepseek_v2","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"kv_lora_rank":32,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":32}"#,
            ),
            (
                "DSA",
                r#"{"model_type":"qwen3","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"index_n_heads":4,"index_topk":16}"#,
            ),
            (
                "Mamba-2",
                r#"{"model_type":"nemotron_h","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"hybrid_override_pattern":"M*"}"#,
            ),
            (
                "mHC",
                r#"{"model_type":"qwen3","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"mhc_streams":4}"#,
            ),
            (
                "Engram",
                r#"{"model_type":"qwen3","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"engram_layer_ids":[1]}"#,
            ),
            (
                "iRoPE",
                r#"{"model_type":"llama4","text_config":{"model_type":"llama4_text","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"no_rope_layer_interval":2,"attn_temperature_tuning":true,"floor_scale":8192,"attn_scale":0.1}}"#,
            ),
        ];

        let qsa_arch = ModelArchConfig::from_json_str(
            r#"{"model_type":"qwen4","vocab_size":1024,"hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"indexer_n_heads":4,"indexer_budget":16}"#,
        )?;
        assert!(!uses_frontier_cpu_path_arch_for_backend(
            &qsa_arch,
            &[],
            AccelBackend::Metal
        ));
        assert!(!uses_frontier_cpu_path_arch_for_backend(
            &qsa_arch,
            &[],
            AccelBackend::Cuda
        ));
        assert!(uses_frontier_cpu_path_arch_for_backend(
            &qsa_arch,
            &[],
            AccelBackend::Vulkan
        ));
        assert!(uses_frontier_cpu_path_arch(&qsa_arch, &[]));

        for (label, cfg_json) in cases {
            let arch = ModelArchConfig::from_json_str(cfg_json)?;
            for gpu_backend in [AccelBackend::Metal, AccelBackend::Cuda] {
                let spec = ModelSpec {
                    id: format!("frontier-{label}"),
                    aliases: Vec::new(),
                    path: String::new(),
                    task: ModelTaskKind::Chat,
                    quantization: QuantizationMode::Auto,
                    kv_cache_dtype: KvCacheDtype::Fp8,
                    residency: ResidencyMode::Always,
                    max_context_len: 1024,
                    sla_min_kv_tokens: 1024,
                    sla_target_tpot_ms: 35,
                    hard_fuse_tpot_ms: 250,
                    mtp_steps: "auto".to_owned(),
                    default_dimensions: None,
                    idle_unload_secs: None,
                    mm_max_images_per_req: None,
                    mm_max_pixels: None,
                    defaults: Default::default(),
                };
                let mut decision =
                    solve_placement(cpu_dev.info(), &HardwareConfig::default(), &spec, &arch);
                decision.active_execution_backend = gpu_backend;
                reconcile_frontier_placement_backend(&arch, &[], None, &spec, &mut decision);
                assert_eq!(
                    decision.active_execution_backend,
                    AccelBackend::Cpu,
                    "{label} reconciled decision must report Cpu"
                );
                assert!(
                    decision.reason.contains(label),
                    "{label} missing from reconciled reason: {}",
                    decision.reason
                );
            }
        }
        Ok(())
    }
}
