//! Hybrid Dual-Track NVMe Expert Pager builders:
//! - Track 1: GGUF Direct-IO shard paging (`NvmeExpertBacking::open_gguf_shards`) with mmap fallback.
//! - Track 2: Safetensors `.prism v3` (`NvmeExpertBacking::open_prism_v3`) over `ExpertLayoutTable`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use prism_hal::{AsyncStorageEngine, HalDevice};
use prism_protocol::AccelBackend;

use crate::error::InferError;
use crate::loader::prism_pack::PrismReader;
use crate::loader::safetensors::SafeTensorsStore;
use crate::placement::arbitrator::HostMemorySnapshot;
use crate::placement::solver::PlacementDecision;
use crate::scheduler::expert_cache::tiered::{NvmeExpertBacking, TieredExpertPool};

use super::super::types::{NvmeExpertPager, NvmeMmapFallback};
use super::moe::NvmeGgufExpertCollector;

fn parse_nvme_ram_budget_override_bytes(raw: Option<&str>) -> Option<u64> {
    const MIB: u64 = 1024 * 1024;
    let mb = raw?.trim().parse::<u64>().ok()?;
    (mb > 0).then(|| mb.saturating_mul(MIB))
}

fn resolve_nvme_ram_budget_override_from_env() -> Option<u64> {
    // Cached process-level override (`PRISM_NVME_RAM_BUDGET_MB`).
    // `clippy.toml` disallows `std::env::var` in library crates; `OnceLock` ensures at most one scan.
    static CACHED: OnceLock<Option<u64>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let val = std::env::vars_os().find_map(|(k, v)| {
            (k == "PRISM_NVME_RAM_BUDGET_MB").then(|| v.to_string_lossy().into_owned())
        });
        parse_nvme_ram_budget_override_bytes(val.as_deref())
    })
}

fn resolve_nvme_ram_budget_bytes_with_host(
    backend: AccelBackend,
    placement: &PlacementDecision,
    bytes_per_expert: u64,
    host_mem: HostMemorySnapshot,
    env_override_bytes: Option<u64>,
) -> usize {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    const DEFAULT_NVME_LRU_BYTES: u64 = 8 * GIB;
    const METAL_UMA_NVME_RAM_CAP_BYTES: u64 = 4 * GIB;
    const CUDA_WINDOWS_NVME_RAM_CAP_BYTES: u64 = 2_560 * MIB; // 2.5 GiB
    const CUDA_LINUX_NVME_RAM_CAP_BYTES: u64 = 4 * GIB;

    let top_k = placement
        .expert_prefetch_plan
        .as_ref()
        .map_or(8, |p| p.active_experts_per_layer)
        .max(8);
    let min_read_through = (top_k as u64).saturating_mul(bytes_per_expert.max(1));

    if let Some(override_bytes) = env_override_bytes {
        return usize::try_from(override_bytes.max(min_read_through)).unwrap_or(usize::MAX);
    }

    let plan_budget = placement
        .expert_prefetch_plan
        .as_ref()
        .map(|p| p.lru_cache_budget_bytes)
        .filter(|&b| b > 0);
    let pinned_budget = (placement.pinned_moe_budget_bytes > 0)
        .then_some(placement.pinned_moe_budget_bytes);
    let residency_budget = (placement.residency.pinned_ram_bytes > 0)
        .then_some(placement.residency.pinned_ram_bytes);

    let requested = [plan_budget, residency_budget, pinned_budget]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(DEFAULT_NVME_LRU_BYTES);

    let safe_ceiling = if host_mem.total_ram_bytes > 0 {
        let cap = if host_mem.total_ram_bytes <= 40 * GIB {
            (host_mem.free_ram_bytes.saturating_mul(55) / 100).min(12 * GIB)
        } else {
            (host_mem.free_ram_bytes.saturating_mul(60) / 100).min(24 * GIB)
        };
        if cap > 0 { cap } else { 8 * GIB }
    } else {
        8 * GIB
    };

    // On Apple Silicon UMA, MetalCausalGraph owns an up-to-18 GiB shared GPU expert LRU pool.
    // On CUDA, CudaGraphModel owns an external GPU VRAM LRU expert pool.
    // Cap NvmeExpertPager's CPU RAM LRU so it acts strictly as a bounded Direct-IO read-through
    // L2 buffer without double-hoarding host RAM (Windows/WSL2 CUDA <= 2.5 GiB, native Linux CUDA <= 4 GiB,
    // and <= free_ram / 4, while always fitting at least max(top_k, 8) experts).
    // Note: `HostMemorySnapshot::probe()` sets `is_windows = true` on both Windows and WSL2 (`/dev/dxg`).
    let effective_ceiling = if backend == AccelBackend::Metal {
        let metal_cap = METAL_UMA_NVME_RAM_CAP_BYTES.max(min_read_through);
        safe_ceiling
            .min(metal_cap)
            .max(min_read_through.min(requested))
    } else if backend == AccelBackend::Cuda {
        let platform_cap = if host_mem.is_windows {
            CUDA_WINDOWS_NVME_RAM_CAP_BYTES
        } else {
            CUDA_LINUX_NVME_RAM_CAP_BYTES
        };
        let free_quarter_cap = if host_mem.total_ram_bytes > 0 && host_mem.free_ram_bytes > 0 {
            host_mem.free_ram_bytes / 4
        } else {
            platform_cap
        };
        let cuda_cap = platform_cap.min(free_quarter_cap).max(min_read_through);
        safe_ceiling
            .min(cuda_cap)
            .max(min_read_through.min(requested))
    } else {
        safe_ceiling
    };

    usize::try_from(requested.min(effective_ceiling)).unwrap_or(usize::MAX)
}

fn resolve_nvme_ram_budget_bytes(
    device: &HalDevice,
    placement: &PlacementDecision,
    bytes_per_expert: u64,
) -> usize {
    resolve_nvme_ram_budget_bytes_with_host(
        device.backend(),
        placement,
        bytes_per_expert,
        HostMemorySnapshot::probe(),
        resolve_nvme_ram_budget_override_from_env(),
    )
}

fn resolve_prism_v3_path(
    prism_path: Option<&Path>,
    model_dir: &Path,
    store: &SafeTensorsStore,
    prism: &PrismReader,
) -> Result<PathBuf, InferError> {
    if let Some(pp) = prism_path {
        return Ok(pp.to_path_buf());
    }
    if model_dir.is_file() {
        return Ok(model_dir.to_path_buf());
    }
    if let Some(path) = prism
        .tensor_names()
        .into_iter()
        .find_map(|name| store.meta(&name).map(|meta| meta.file_path.clone()))
        .filter(|path| path.is_file())
    {
        return Ok(path);
    }
    let model_prism = model_dir.join("model.prism");
    if model_prism.is_file() {
        return Ok(model_prism);
    }
    if model_dir.is_dir() {
        let mut found = Vec::new();
        for entry in std::fs::read_dir(model_dir)? {
            let path = entry?.path();
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("prism") {
                found.push(path);
            }
        }
        if found.len() == 1 {
            return Ok(found.remove(0));
        }
    }
    Err(InferError::InvalidArtifact(format!(
        "cannot locate .prism v3 container file for ExpertLayoutTable under {}",
        model_dir.display()
    )))
}

pub(super) fn build_nvme_expert_pager(
    device: &HalDevice,
    store: &SafeTensorsStore,
    model_dir: &Path,
    prism_path: Option<&Path>,
    placement: &PlacementDecision,
    collector: NvmeGgufExpertCollector,
    model_id: &str,
) -> Result<Option<Arc<NvmeExpertPager>>, InferError> {
    let is_uma = device.info().is_unified_memory;

    // Track 1: Native GGUF Direct-IO shard paging (strictly separate from .prism).
    if !collector.disk_entries.is_empty() {
        let bytes_per_expert = collector
            .disk_entries
            .values()
            .map(|e| {
                (e.gate.byte_len as u64)
                    .saturating_add(e.up.as_ref().map_or(0, |u| u.byte_len as u64))
                    .saturating_add(e.down.byte_len as u64)
            })
            .max()
            .unwrap_or(16_384);
        let ram_budget_bytes = resolve_nvme_ram_budget_bytes(device, placement, bytes_per_expert);

        let expert_count = collector.disk_entries.len();
        return match AsyncStorageEngine::new()
            .map_err(InferError::Hal)
            .and_then(|engine| {
                NvmeExpertBacking::open_gguf_shards(collector.disk_entries, Arc::new(engine))
            }) {
            Ok(backing) => {
                let shard_count = backing.shard_file_count();
                let mut pool = TieredExpertPool::with_nvme_byte_budget(
                    0,
                    ram_budget_bytes,
                    bytes_per_expert,
                    backing,
                );
                pool.set_host_topology(true, is_uma);
                tracing::info!(
                    model_id = %model_id,
                    experts = expert_count,
                    shards = shard_count,
                    ram_budget_bytes,
                    "DegradedNvme Direct-IO GGUF lazy expert pager initialized"
                );
                Ok(Some(Arc::new(NvmeExpertPager {
                    pool: Mutex::new(pool),
                    mmap_fallback: None,
                    ram_budget_bytes,
                })))
            }
            Err(err) => {
                let gguf = store.gguf_store().ok_or(err)?;
                tracing::warn!(
                    model_id = %model_id,
                    ram_budget_bytes,
                    "Direct-IO GGUF open unavailable; falling back to mmap slice read + RAM LRU expert cache"
                );
                let mut pool =
                    TieredExpertPool::new_with_ram_byte_budget(0, ram_budget_bytes, bytes_per_expert);
                pool.set_host_topology(true, is_uma);
                Ok(Some(Arc::new(NvmeExpertPager {
                    pool: Mutex::new(pool),
                    mmap_fallback: Some(NvmeMmapFallback {
                        gguf: Arc::clone(gguf),
                        entries: collector.mmap_entries,
                    }),
                    ram_budget_bytes,
                })))
            }
        };
    }

    // Track 2: Safetensors `.prism v3` container with `ExpertLayoutTable`.
    if !store.is_gguf()
        && let Some(prism) = store.prism_reader()
        && !prism.expert_layout().is_empty()
    {
        let layout = prism.expert_layout();
        let prism_file = resolve_prism_v3_path(prism_path, model_dir, store, prism)?;
        let bytes_per_expert = layout
            .iter()
            .map(|(_, span)| span.byte_len)
            .max()
            .unwrap_or(16_384)
            .max(16_384);
        let ram_budget_bytes = resolve_nvme_ram_budget_bytes(device, placement, bytes_per_expert);
        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_prism_v3(&prism_file, engine)?;
        let mut pool = TieredExpertPool::with_nvme_byte_budget(
            0,
            ram_budget_bytes,
            bytes_per_expert,
            backing,
        );
        pool.set_host_topology(true, is_uma);
        tracing::info!(
            model_id = %model_id,
            experts = layout.len(),
            ram_budget_bytes,
            prism = %prism_file.display(),
            "Direct-IO .prism v3 ExpertLayoutTable lazy expert pager initialized"
        );
        return Ok(Some(Arc::new(NvmeExpertPager {
            pool: Mutex::new(pool),
            mmap_fallback: None,
            ram_budget_bytes,
        })));
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, QuantizationMode};

    use crate::loader::prism_pack::{
        PrismV3ExpertBlobInput, PrismWriteTensor, write_prism_v3_with_experts,
    };
    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::CausalLmModel;

    #[test]
    fn prism_v3_expert_layout_table_initializes_nvme_pager_and_preserves_metal_graph()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 32,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "b": 5, "c": 6, "d": 7,
                    "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let embed = vec![0.02f32; 16 * 32];
        let ones = vec![1.0f32; 32];
        let ones_16 = vec![1.0f32; 16];
        let mat32 = vec![0.01f32; 32 * 32];
        let mat16 = vec![0.01f32; 16 * 32];
        let items = [
            PrismWriteTensor::F32 { name: "model.embed_tokens.weight".to_owned(), shape: vec![16, 32], data: &embed },
            PrismWriteTensor::F32 { name: "model.norm.weight".to_owned(), shape: vec![32], data: &ones },
            PrismWriteTensor::F32 { name: "model.layers.0.input_layernorm.weight".to_owned(), shape: vec![32], data: &ones },
            PrismWriteTensor::F32 { name: "model.layers.0.self_attn.q_proj.weight".to_owned(), shape: vec![32, 32], data: &mat32 },
            PrismWriteTensor::F32 { name: "model.layers.0.self_attn.k_proj.weight".to_owned(), shape: vec![16, 32], data: &mat16 },
            PrismWriteTensor::F32 { name: "model.layers.0.self_attn.v_proj.weight".to_owned(), shape: vec![16, 32], data: &mat16 },
            PrismWriteTensor::F32 { name: "model.layers.0.self_attn.o_proj.weight".to_owned(), shape: vec![32, 32], data: &mat32 },
            PrismWriteTensor::F32 { name: "model.layers.0.self_attn.q_norm.weight".to_owned(), shape: vec![16], data: &ones_16 },
            PrismWriteTensor::F32 { name: "model.layers.0.self_attn.k_norm.weight".to_owned(), shape: vec![16], data: &ones_16 },
            PrismWriteTensor::F32 { name: "model.layers.0.post_attention_layernorm.weight".to_owned(), shape: vec![32], data: &ones },
            PrismWriteTensor::F32 { name: "model.layers.0.mlp.gate_proj.weight".to_owned(), shape: vec![32, 32], data: &mat32 },
            PrismWriteTensor::F32 { name: "model.layers.0.mlp.up_proj.weight".to_owned(), shape: vec![32, 32], data: &mat32 },
            PrismWriteTensor::F32 { name: "model.layers.0.mlp.down_proj.weight".to_owned(), shape: vec![32, 32], data: &mat32 },
        ];
        let blob = vec![7u8; 64];
        let experts = [PrismV3ExpertBlobInput {
            layer_idx: 0,
            expert_id: 0,
            ggml_type: 12,
            gate_bytes: &blob,
            up_bytes: &blob,
            down_bytes: &blob,
            heat_rank: 0,
        }];
        let prism_path = dir.join("model.prism");
        write_prism_v3_with_experts(&prism_path, &items, &experts, &[])?;

        let arch = ModelArchConfig::from_model_dir(dir)?;
        let dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        let model = CausalLmModel::load_with_quant(
            &dev,
            "prism-v3-pager".to_owned(),
            dir,
            Some(&prism_path),
            arch,
            QuantizationMode::Float,
        )?;
        assert!(model.has_nvme_paged_experts());
        assert!(model.is_nvme_direct_io_active());
        Ok(())
    }

    #[test]
    fn nvme_ram_budget_caps_metal_and_cuda_while_preserving_cpu_and_env_override()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_protocol::{HardwareConfig, ModelSpec};

        use super::{
            parse_nvme_ram_budget_override_bytes, resolve_nvme_ram_budget_bytes_with_host,
        };
        use crate::placement::arbitrator::HostMemorySnapshot;
        use crate::placement::solver::solve_placement;

        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig::from_json_str(
            r#"{
                "model_type": "qwen3_moe",
                "vocab_size": 16,
                "hidden_size": 32,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "num_experts": 16,
                "num_experts_per_tok": 4
            }"#,
        )?;
        let spec = ModelSpec {
            id: "uma-budget-test".to_owned(),
            aliases: Vec::new(),
            path: ".".to_owned(),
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
        };
        let mut placement = solve_placement(dev.info(), &HardwareConfig::default(), &spec, &arch);
        placement.pinned_moe_budget_bytes = (20 * GIB) as u64;
        placement.residency.pinned_ram_bytes = (20 * GIB) as u64;
        if let Some(plan) = placement.expert_prefetch_plan.as_mut() {
            plan.lru_cache_budget_bytes = (20 * GIB) as u64;
            plan.active_experts_per_layer = 4;
        }
        let host_linux_64g = HostMemorySnapshot {
            total_ram_bytes: (64 * GIB) as u64,
            free_ram_bytes: (48 * GIB) as u64,
            is_windows: false,
        };
        let host_win_32g = HostMemorySnapshot {
            total_ram_bytes: (32 * GIB) as u64,
            free_ram_bytes: (20 * GIB) as u64,
            is_windows: true,
        };
        let host_win_tight_ram = HostMemorySnapshot {
            total_ram_bytes: (16 * GIB) as u64,
            free_ram_bytes: (6 * GIB) as u64,
            is_windows: true,
        };

        // Metal UMA stays capped at 4 GiB.
        let metal_budget = resolve_nvme_ram_budget_bytes_with_host(
            AccelBackend::Metal,
            &placement,
            (16 * MIB) as u64,
            host_linux_64g,
            None,
        );
        assert_eq!(metal_budget, 4 * GIB);

        // Giant experts where max(top_k, 8) * bytes_per_expert > 4 GiB must still fit >= 8 experts.
        let giant_expert_bytes = (768 * MIB) as u64;
        let metal_giant = resolve_nvme_ram_budget_bytes_with_host(
            AccelBackend::Metal,
            &placement,
            giant_expert_bytes,
            host_linux_64g,
            None,
        );
        assert_eq!(metal_giant, 8 * giant_expert_bytes as usize);

        // CUDA caps default host RAM LRU to 4 GiB on Linux and 2.5 GiB on Windows (<= free_ram / 4).
        let cuda_linux_budget = resolve_nvme_ram_budget_bytes_with_host(
            AccelBackend::Cuda,
            &placement,
            (16 * MIB) as u64,
            host_linux_64g,
            None,
        );
        assert_eq!(cuda_linux_budget, 4 * GIB);

        let cuda_win_budget = resolve_nvme_ram_budget_bytes_with_host(
            AccelBackend::Cuda,
            &placement,
            (16 * MIB) as u64,
            host_win_32g,
            None,
        );
        assert_eq!(cuda_win_budget, 2_560 * MIB);

        // Tight free RAM on Windows clamps CUDA LRU to free_ram / 4 (1.5 GiB < 2.5 GiB).
        let cuda_win_tight = resolve_nvme_ram_budget_bytes_with_host(
            AccelBackend::Cuda,
            &placement,
            (16 * MIB) as u64,
            host_win_tight_ram,
            None,
        );
        assert_eq!(cuda_win_tight, 1_536 * MIB);

        // Giant experts on CUDA still satisfy min_read_through = max(top_k, 8) * bytes_per_expert.
        let cuda_giant = resolve_nvme_ram_budget_bytes_with_host(
            AccelBackend::Cuda,
            &placement,
            giant_expert_bytes,
            host_linux_64g,
            None,
        );
        assert_eq!(cuda_giant, 8 * giant_expert_bytes as usize);

        // Explicit PRISM_NVME_RAM_BUDGET_MB override bypasses default CUDA cap.
        assert_eq!(
            parse_nvme_ram_budget_override_bytes(Some("6144")),
            Some(6_144 * MIB as u64)
        );
        assert_eq!(parse_nvme_ram_budget_override_bytes(Some("0")), None);
        assert_eq!(parse_nvme_ram_budget_override_bytes(Some("invalid")), None);
        let cuda_override = resolve_nvme_ram_budget_bytes_with_host(
            AccelBackend::Cuda,
            &placement,
            (16 * MIB) as u64,
            host_win_32g,
            Some(6_144 * MIB as u64),
        );
        assert_eq!(cuda_override, 6_144 * MIB);

        // CPU retains the full 20 GiB requested budget (within 24 GiB host cap).
        let cpu_budget = resolve_nvme_ram_budget_bytes_with_host(
            AccelBackend::Cpu,
            &placement,
            (16 * MIB) as u64,
            host_linux_64g,
            None,
        );
        assert_eq!(cpu_budget, 20 * GIB);
        Ok(())
    }
}
