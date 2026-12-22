//! L3 3-Tier Expert Pool (`Tier1 VRAM W-TinyLFU -> Tier2 RAM -> Tier3 NVMe Direct-IO`)
//! with 3-way Cold-Expert Routing (`HostStageZeroCopy | CpuSimdNumaInPlace | CeDmaLayerMajorBatch`),
//! Adaptive Lookahead Degradation Guardrail, and `expert_heat.bin` telemetry export.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

mod prefetcher;
#[cfg(test)]
mod yield_tests;

pub use prefetcher::TieredPressureShrinkOutcome;
use prefetcher::AsyncGgufPrefetcher;
#[cfg(test)]
use prefetcher::PrefetchBatchDone;

use prism_hal::{
    AlignedIoBuffer, AsyncStorageEngine, DirectIoFile, GgmlQuantKind, IoPriority,
    PRISM_STORAGE_ALIGN_BYTES, PrioritizedDirectReadItem, PrioritizedReadError, StorageIoStats,
};

use crate::error::InferError;
use crate::loader::gguf::GgufExpertShardSpan;
use crate::loader::prism_pack::{
    ExpertBlobSpan, ExpertHeatRecord, ExpertLayoutTable, PrismReader, read_expert_heat_file,
    write_expert_heat_file,
};

use super::{ExpertCachePool, ExpertKey, ExpertResidency, PinnedStepHandle};

const DEFAULT_INVALID_PREFETCH_THRESHOLD: f64 = 0.35;
const DEFAULT_MIN_PREFETCH_SAMPLES: u64 = 4;
const DEFAULT_MAX_BEHIND_READ_AHEAD_NS: u64 = 2_000_000;
const DEFAULT_MAX_READ_AHEAD_BLOCKED: u64 = 8;
const MAX_RECENT_EXPERTS_PER_LAYER: usize = 16;
const MAX_GGUF_HOT_PREFETCH_EXPERTS: usize = 4;
const PREFETCH_QUEUE_CAPACITY: usize = 4;
const PREFETCH_COMPLETED_CAPACITY: usize = 4;
const MAX_CONSECUTIVE_PREFETCH_IO_ERRORS: u32 = 3;
const PREFETCH_RECENT_TICK_GUARD: u64 = 4;
const SPECULATIVE_PREFETCH_WINDOW_SIZE: usize = 64;
const SPECULATIVE_PREFETCH_MIN_SAMPLES: usize = 8;
const SPECULATIVE_PREFETCH_MIN_HIT_RATE: f64 = 0.25;
const SPECULATIVE_BACKOFF_BASE_STEPS: u32 = 8;
const SPECULATIVE_BACKOFF_MAX_STEPS: u32 = 64;

/// Sliding-window (N=64) hit-rate backoff guard for explicit speculative Router lookahead.
/// Temporarily cools down on poor hit rates and auto-probes after cooldown instead of
/// permanently latching lookahead disabled across context switches.
#[derive(Debug, Default)]
struct SpeculativePrefetchGuard {
    window: VecDeque<bool>,
    window_hits: usize,
    pending_keys: HashSet<ExpertKey>,
    backoff_remaining_steps: u32,
    backoff_streak: u32,
}

impl SpeculativePrefetchGuard {
    fn record_outcome(&mut self, hit: bool) {
        if self.window.len() == SPECULATIVE_PREFETCH_WINDOW_SIZE
            && let Some(evicted) = self.window.pop_front()
            && evicted
        {
            self.window_hits = self.window_hits.saturating_sub(1);
        }
        self.window.push_back(hit);
        if hit {
            self.window_hits = self.window_hits.saturating_add(1);
            self.backoff_streak = 0;
            self.backoff_remaining_steps = 0;
            return;
        }
        if self.window.len() >= SPECULATIVE_PREFETCH_MIN_SAMPLES
            && self.hit_rate() < SPECULATIVE_PREFETCH_MIN_HIT_RATE
            && self.backoff_remaining_steps == 0
        {
            self.backoff_streak = self.backoff_streak.saturating_add(1).min(4);
            let shift = self.backoff_streak.saturating_sub(1);
            self.backoff_remaining_steps = (SPECULATIVE_BACKOFF_BASE_STEPS << shift)
                .min(SPECULATIVE_BACKOFF_MAX_STEPS);
        }
    }

    fn allow_submission(&mut self) -> bool {
        if self.backoff_remaining_steps > 0 {
            self.backoff_remaining_steps -= 1;
            return false;
        }
        true
    }

    fn hit_rate(&self) -> f64 {
        if self.window.is_empty() {
            1.0
        } else {
            self.window_hits as f64 / self.window.len() as f64
        }
    }

    fn on_key_evicted(&mut self, key: ExpertKey) {
        if self.pending_keys.remove(&key) {
            self.record_outcome(false);
        }
    }

    fn settle_unused_for_layer(&mut self, layer_idx: u16, used_experts: &[u16]) {
        let unused: Vec<ExpertKey> = self
            .pending_keys
            .iter()
            .copied()
            .filter(|k| k.layer_idx == layer_idx && !used_experts.contains(&k.expert_id))
            .collect();
        for key in unused {
            if self.pending_keys.remove(&key) {
                self.record_outcome(false);
            }
        }
    }
}

/// Explicit 3-way cold MoE expert dispatch lane (`docs/infer/06` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColdExpertDispatchLane {
    /// Tiny RAM miss (`miss_count <= 2 && batch_tokens <= 2 && expert_in_ram`):
    /// GPU SM direct zero-copy `HOST_STAGE` fast lane avoiding Host wakeup / CE DMA queue bubbles.
    HostStageZeroCopy,
    /// Low-M / short decode (`batch_tokens <= 4`):
    /// NUMA first-touch CPU SIMD in-place compute saturating host DDR5 bandwidth.
    CpuSimdNumaInPlace,
    /// Long Prefill / high-M batch (`batch_tokens >= 8` or Prompt Group):
    /// Copy-Engine H2D DMA + layer-major grouped expert prefill.
    CeDmaLayerMajorBatch,
}

/// Inputs driving the 3-way dynamic cold-expert router.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColdExpertRouteQuery {
    pub miss_count: usize,
    pub batch_tokens: usize,
    pub expert_in_ram: bool,
    pub is_prompt_group: bool,
    pub has_host_ram_cpu_winner: bool,
    pub is_unified_memory: bool,
}

/// Routes cold MoE misses across the 3 explicit execution lanes:
/// 1. `HostStageZeroCopy` when `miss_count <= 2 && batch_tokens <= 2 && expert_in_ram` (not Prompt Group);
/// 2. `CpuSimdNumaInPlace` when `batch_tokens <= 4` on discrete-GPU NUMA host RAM;
/// 3. `CeDmaLayerMajorBatch` when `batch_tokens >= 8` or Prompt Group (or UMA/no CPU winner).
#[must_use]
pub fn select_cold_expert_dispatch_lane(query: ColdExpertRouteQuery) -> ColdExpertDispatchLane {
    if query.batch_tokens >= 8 || query.is_prompt_group {
        return ColdExpertDispatchLane::CeDmaLayerMajorBatch;
    }
    if query.miss_count > 0
        && query.miss_count <= 2
        && query.batch_tokens <= 2
        && query.expert_in_ram
    {
        return ColdExpertDispatchLane::HostStageZeroCopy;
    }
    if query.batch_tokens <= 4 && query.has_host_ram_cpu_winner && !query.is_unified_memory {
        return ColdExpertDispatchLane::CpuSimdNumaInPlace;
    }
    if query.expert_in_ram && query.miss_count > 0 && query.miss_count <= 2 {
        ColdExpertDispatchLane::HostStageZeroCopy
    } else {
        ColdExpertDispatchLane::CeDmaLayerMajorBatch
    }
}

/// Threshold configuration for the Adaptive Lookahead Degradation Guardrail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveLookaheadConfig {
    pub initial_prefetch_depth: u32,
    pub max_invalid_prefetch_ratio: f64,
    pub min_prefetch_samples: u64,
    pub max_behind_read_ahead_ns: u64,
    pub max_read_ahead_blocked_count: u64,
}

impl Default for AdaptiveLookaheadConfig {
    fn default() -> Self {
        Self {
            initial_prefetch_depth: 2,
            max_invalid_prefetch_ratio: DEFAULT_INVALID_PREFETCH_THRESHOLD,
            min_prefetch_samples: DEFAULT_MIN_PREFETCH_SAMPLES,
            max_behind_read_ahead_ns: DEFAULT_MAX_BEHIND_READ_AHEAD_NS,
            max_read_ahead_blocked_count: DEFAULT_MAX_READ_AHEAD_BLOCKED,
        }
    }
}

/// File-backed byte range for one GGML tensor slice inside a `.gguf` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorDiskSpan {
    pub shard_path: PathBuf,
    pub file_offset: u64,
    pub byte_len: usize,
    pub quant_kind: GgmlQuantKind,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl From<GgufExpertShardSpan> for GgufTensorDiskSpan {
    fn from(span: GgufExpertShardSpan) -> Self {
        Self {
            shard_path: span.shard_path,
            file_offset: span.file_offset,
            byte_len: span.byte_len,
            quant_kind: span.quant_kind,
            out_dim: span.out_dim,
            in_dim: span.in_dim,
        }
    }
}

/// Lightweight disk metadata for one 3D GGUF MoE expert (`gate`, optional `up`, `down`, plus optional biases).
#[derive(Debug, Clone)]
pub struct GgufExpertDiskEntry {
    pub gate: GgufTensorDiskSpan,
    /// `None` when the checkpoint stores a fused `gate_up` projection in `gate`.
    pub up: Option<GgufTensorDiskSpan>,
    pub down: GgufTensorDiskSpan,
    pub gate_bias: Option<Vec<f32>>,
    pub up_bias: Option<Vec<f32>>,
    pub down_bias: Option<Vec<f32>>,
}

/// Zero-copy handle to a RAM-resident or freshly Direct-IO loaded GGML MoE expert payload.
#[derive(Debug, Clone)]
pub struct CachedGgufExpert {
    pub gate_kind: GgmlQuantKind,
    pub gate_out_dim: usize,
    pub gate_in_dim: usize,
    pub gate_bytes: usize,
    pub up_kind: Option<GgmlQuantKind>,
    pub up_out_dim: usize,
    pub up_in_dim: usize,
    pub up_bytes: usize,
    pub down_kind: GgmlQuantKind,
    pub down_out_dim: usize,
    pub down_in_dim: usize,
    pub down_bytes: usize,
    pub gate_bias: Option<Arc<[f32]>>,
    pub up_bias: Option<Arc<[f32]>>,
    pub down_bias: Option<Arc<[f32]>>,
    buffer: Arc<AlignedIoBuffer>,
}

impl CachedGgufExpert {
    /// Constructs a [`CachedGgufExpert`] from pre-sliced GGML buffers (e.g. mmap fallback).
    pub fn from_raw_slices(
        entry: &GgufExpertDiskEntry,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Result<Self, InferError> {
        let payload_len = gate.len() + up.len() + down.len();
        if payload_len == 0 {
            return Err(InferError::InvalidArtifact(
                "GGUF expert payload cannot be empty".to_owned(),
            ));
        }
        let mut buf = AlignedIoBuffer::new(payload_len)?;
        let dst = buf.as_mut_slice();
        dst[..gate.len()].copy_from_slice(gate);
        dst[gate.len()..gate.len() + up.len()].copy_from_slice(up);
        dst[gate.len() + up.len()..payload_len].copy_from_slice(down);
        let meta = RamGgufMeta::from_disk_entry(entry);
        Ok(Self {
            gate_kind: meta.gate_kind,
            gate_out_dim: meta.gate_out_dim,
            gate_in_dim: meta.gate_in_dim,
            gate_bytes: gate.len(),
            up_kind: meta.up_kind,
            up_out_dim: meta.up_out_dim,
            up_in_dim: meta.up_in_dim,
            up_bytes: up.len(),
            down_kind: meta.down_kind,
            down_out_dim: meta.down_out_dim,
            down_in_dim: meta.down_in_dim,
            down_bytes: down.len(),
            gate_bias: meta.gate_bias,
            up_bias: meta.up_bias,
            down_bias: meta.down_bias,
            buffer: Arc::new(buf),
        })
    }

    #[must_use]
    pub fn gate_slice(&self) -> &[u8] {
        &self.buffer.as_slice()[..self.gate_bytes]
    }

    #[must_use]
    pub fn up_slice(&self) -> &[u8] {
        let start = self.gate_bytes;
        let end = start + self.up_bytes;
        &self.buffer.as_slice()[start..end]
    }

    #[must_use]
    pub fn down_slice(&self) -> &[u8] {
        let start = self.gate_bytes + self.up_bytes;
        let end = start + self.down_bytes;
        &self.buffer.as_slice()[start..end]
    }
}

#[derive(Debug, Clone)]
struct IndexedTensorSpan {
    shard_idx: usize,
    file_offset: u64,
    byte_len: usize,
    quant_kind: GgmlQuantKind,
    out_dim: usize,
    in_dim: usize,
}

#[derive(Debug, Clone)]
struct IndexedGgufExpert {
    gate: IndexedTensorSpan,
    up: Option<IndexedTensorSpan>,
    down: IndexedTensorSpan,
    gate_bias: Option<Arc<[f32]>>,
    up_bias: Option<Arc<[f32]>>,
    down_bias: Option<Arc<[f32]>>,
}

#[derive(Debug, Clone)]
struct RamGgufMeta {
    gate_kind: GgmlQuantKind,
    gate_out_dim: usize,
    gate_in_dim: usize,
    up_kind: Option<GgmlQuantKind>,
    up_out_dim: usize,
    up_in_dim: usize,
    down_kind: GgmlQuantKind,
    down_out_dim: usize,
    down_in_dim: usize,
    gate_bias: Option<Arc<[f32]>>,
    up_bias: Option<Arc<[f32]>>,
    down_bias: Option<Arc<[f32]>>,
}

impl RamGgufMeta {
    fn from_indexed(entry: &IndexedGgufExpert) -> Self {
        Self {
            gate_kind: entry.gate.quant_kind,
            gate_out_dim: entry.gate.out_dim,
            gate_in_dim: entry.gate.in_dim,
            up_kind: entry.up.as_ref().map(|u| u.quant_kind),
            up_out_dim: entry.up.as_ref().map_or(0, |u| u.out_dim),
            up_in_dim: entry.up.as_ref().map_or(0, |u| u.in_dim),
            down_kind: entry.down.quant_kind,
            down_out_dim: entry.down.out_dim,
            down_in_dim: entry.down.in_dim,
            gate_bias: entry.gate_bias.clone(),
            up_bias: entry.up_bias.clone(),
            down_bias: entry.down_bias.clone(),
        }
    }

    fn from_disk_entry(entry: &GgufExpertDiskEntry) -> Self {
        Self {
            gate_kind: entry.gate.quant_kind,
            gate_out_dim: entry.gate.out_dim,
            gate_in_dim: entry.gate.in_dim,
            up_kind: entry.up.as_ref().map(|u| u.quant_kind),
            up_out_dim: entry.up.as_ref().map_or(0, |u| u.out_dim),
            up_in_dim: entry.up.as_ref().map_or(0, |u| u.in_dim),
            down_kind: entry.down.quant_kind,
            down_out_dim: entry.down.out_dim,
            down_in_dim: entry.down.in_dim,
            gate_bias: entry.gate_bias.as_deref().map(Arc::from),
            up_bias: entry.up_bias.as_deref().map(Arc::from),
            down_bias: entry.down_bias.as_deref().map(Arc::from),
        }
    }
}

struct AlignedWindow {
    aligned_off: u64,
    head_skip: usize,
    aligned_len: usize,
    valid_bytes_cap: usize,
}

fn compute_aligned_window(
    file_offset: u64,
    byte_len: usize,
    file_len: u64,
) -> Result<AlignedWindow, InferError> {
    if byte_len == 0 {
        return Err(InferError::InvalidArtifact(
            "GGUF expert span byte_len must be > 0".to_owned(),
        ));
    }
    let align = PRISM_STORAGE_ALIGN_BYTES as u64;
    let byte_len_u64 = u64::try_from(byte_len).map_err(|_| {
        InferError::InvalidArtifact("GGUF expert span byte_len overflows u64".to_owned())
    })?;
    let raw_end = file_offset.checked_add(byte_len_u64).ok_or_else(|| {
        InferError::InvalidArtifact("GGUF expert span offset overflow".to_owned())
    })?;
    if raw_end > file_len {
        return Err(InferError::InvalidArtifact(format!(
            "GGUF expert span {file_offset}..{raw_end} exceeds shard len {file_len}"
        )));
    }
    let aligned_off = file_offset & !(align - 1);
    let head_skip = usize::try_from(file_offset - aligned_off).map_err(|_| {
        InferError::InvalidArtifact("GGUF head_skip overflows usize".to_owned())
    })?;
    let span_from_aligned = raw_end - aligned_off;
    let aligned_len_u64 = span_from_aligned
        .checked_next_multiple_of(align)
        .ok_or_else(|| {
            InferError::InvalidArtifact("GGUF aligned read length overflow".to_owned())
        })?;
    let aligned_len = usize::try_from(aligned_len_u64).map_err(|_| {
        InferError::InvalidArtifact("GGUF aligned_len overflows usize".to_owned())
    })?;
    let eof_avail = usize::try_from(file_len - aligned_off).unwrap_or(usize::MAX);
    let valid_bytes_cap = eof_avail.min(aligned_len);
    Ok(AlignedWindow {
        aligned_off,
        head_skip,
        aligned_len,
        valid_bytes_cap,
    })
}

enum NvmeBackingKind {
    PrismV3 {
        file: DirectIoFile,
    },
    GgufShards {
        files: Vec<DirectIoFile>,
        entries: HashMap<ExpertKey, IndexedGgufExpert>,
    },
}

struct LoadedNvmeExpert {
    key: ExpertKey,
    nvme_bytes_read: u64,
    payload: RamInsertPayload,
}

enum ReadMissesError {
    ReadAheadBlockedByParked,
    Cancelled,
    Infer(InferError),
}

/// Tier-3 NVMe Direct-IO backing attached to a `.prism v3` container or native `.gguf` shards.
pub struct NvmeExpertBacking {
    engine: Arc<AsyncStorageEngine>,
    layout: ExpertLayoutTable,
    sorted_layers: Vec<u16>,
    kind: NvmeBackingKind,
}

fn collect_sorted_layers(layout: &ExpertLayoutTable) -> Vec<u16> {
    let mut layers: Vec<u16> = layout.iter().map(|((layer_idx, _), _)| layer_idx).collect();
    layers.sort_unstable();
    layers.dedup();
    layers
}

impl NvmeExpertBacking {
    /// Opens a `.prism v3` container for Direct-IO expert paging using `engine`.
    pub fn open_prism_v3(path: &Path, engine: Arc<AsyncStorageEngine>) -> Result<Self, InferError> {
        let reader = PrismReader::open(path)?;
        let layout = reader.expert_layout().clone();
        if layout.is_empty() {
            return Err(InferError::InvalidArtifact(format!(
                ".prism {} contains no v3 ExpertLayoutTable entries for Direct-IO",
                path.display()
            )));
        }
        let sorted_layers = collect_sorted_layers(&layout);
        let file = engine.open_direct(path)?;
        Ok(Self {
            engine,
            layout,
            sorted_layers,
            kind: NvmeBackingKind::PrismV3 { file },
        })
    }

    /// Opens one or more `.gguf` shards directly for sector-aligned Direct-IO expert paging
    /// without `.prism` repacking or file duplication, opening one [`DirectIoFile`] per unique shard.
    pub fn open_gguf_shards(
        entries: HashMap<ExpertKey, GgufExpertDiskEntry>,
        engine: Arc<AsyncStorageEngine>,
    ) -> Result<Self, InferError> {
        if entries.is_empty() {
            return Err(InferError::InvalidArtifact(
                "open_gguf_shards requires at least one expert entry".to_owned(),
            ));
        }

        let mut ordered: Vec<(ExpertKey, GgufExpertDiskEntry)> = entries.into_iter().collect();
        ordered.sort_by_key(|(k, _)| (k.layer_idx, k.expert_id));

        let mut path_to_idx: HashMap<PathBuf, usize> = HashMap::new();
        let mut files: Vec<DirectIoFile> = Vec::new();
        let mut indexed: HashMap<ExpertKey, IndexedGgufExpert> =
            HashMap::with_capacity(ordered.len());
        let mut layout = ExpertLayoutTable::new();

        let index_span = |span: GgufTensorDiskSpan,
                          path_to_idx: &mut HashMap<PathBuf, usize>,
                          files: &mut Vec<DirectIoFile>|
         -> Result<IndexedTensorSpan, InferError> {
            if span.byte_len == 0 || span.out_dim == 0 || span.in_dim == 0 {
                return Err(InferError::InvalidArtifact(format!(
                    "invalid zero-sized GGUF expert span in {}",
                    span.shard_path.display()
                )));
            }
            let shard_idx = if let Some(&idx) = path_to_idx.get(&span.shard_path) {
                idx
            } else {
                let direct = engine.open_direct(&span.shard_path)?;
                let idx = files.len();
                path_to_idx.insert(span.shard_path.clone(), idx);
                files.push(direct);
                idx
            };
            let file_len = files[shard_idx].file_len();
            let byte_len_u64 = u64::try_from(span.byte_len).map_err(|_| {
                InferError::InvalidArtifact("GGUF expert span byte_len overflows u64".to_owned())
            })?;
            let end = span.file_offset.checked_add(byte_len_u64).ok_or_else(|| {
                InferError::InvalidArtifact("GGUF expert span offset overflow".to_owned())
            })?;
            if end > file_len {
                return Err(InferError::InvalidArtifact(format!(
                    "GGUF expert span {}..{end} exceeds shard {} length {file_len}",
                    span.file_offset,
                    span.shard_path.display()
                )));
            }
            Ok(IndexedTensorSpan {
                shard_idx,
                file_offset: span.file_offset,
                byte_len: span.byte_len,
                quant_kind: span.quant_kind,
                out_dim: span.out_dim,
                in_dim: span.in_dim,
            })
        };

        for (key, entry) in ordered {
            let gate = index_span(entry.gate, &mut path_to_idx, &mut files)?;
            let up = match entry.up {
                Some(u) => Some(index_span(u, &mut path_to_idx, &mut files)?),
                None => None,
            };
            let down = index_span(entry.down, &mut path_to_idx, &mut files)?;

            if let Some(ref b) = entry.gate_bias
                && b.len() != gate.out_dim
            {
                return Err(InferError::InvalidArtifact(format!(
                    "expert ({}, {}) gate_bias len {} != out_dim {}",
                    key.layer_idx,
                    key.expert_id,
                    b.len(),
                    gate.out_dim
                )));
            }
            if let (Some(u), Some(b)) = (&up, &entry.up_bias)
                && b.len() != u.out_dim
            {
                return Err(InferError::InvalidArtifact(format!(
                    "expert ({}, {}) up_bias len {} != out_dim {}",
                    key.layer_idx,
                    key.expert_id,
                    b.len(),
                    u.out_dim
                )));
            }
            if let Some(ref b) = entry.down_bias
                && b.len() != down.out_dim
            {
                return Err(InferError::InvalidArtifact(format!(
                    "expert ({}, {}) down_bias len {} != out_dim {}",
                    key.layer_idx,
                    key.expert_id,
                    b.len(),
                    down.out_dim
                )));
            }

            let gate_bytes = gate.byte_len as u64;
            let up_bytes = up.as_ref().map_or(0, |u| u.byte_len as u64);
            let down_bytes = down.byte_len as u64;
            layout.insert(
                key.layer_idx,
                key.expert_id,
                ExpertBlobSpan {
                    file_offset: gate.file_offset,
                    byte_len: gate_bytes
                        .saturating_add(up_bytes)
                        .saturating_add(down_bytes),
                    ggml_type: gate.quant_kind.ggml_type_id(),
                    gate_bytes,
                    up_bytes,
                    down_bytes,
                    heat_rank: 0,
                    gate_ggml_type: gate.quant_kind.ggml_type_id(),
                    up_ggml_type: up.as_ref().map_or(0, |u| u.quant_kind.ggml_type_id()),
                    down_ggml_type: down.quant_kind.ggml_type_id(),
                },
            );
            indexed.insert(
                key,
                IndexedGgufExpert {
                    gate,
                    up,
                    down,
                    gate_bias: entry.gate_bias.as_deref().map(Arc::from),
                    up_bias: entry.up_bias.as_deref().map(Arc::from),
                    down_bias: entry.down_bias.as_deref().map(Arc::from),
                },
            );
        }

        let sorted_layers = collect_sorted_layers(&layout);
        Ok(Self {
            engine,
            layout,
            sorted_layers,
            kind: NvmeBackingKind::GgufShards {
                files,
                entries: indexed,
            },
        })
    }

    #[must_use]
    pub fn from_parts(
        engine: Arc<AsyncStorageEngine>,
        file: DirectIoFile,
        layout: ExpertLayoutTable,
    ) -> Self {
        let sorted_layers = collect_sorted_layers(&layout);
        Self {
            engine,
            layout,
            sorted_layers,
            kind: NvmeBackingKind::PrismV3 { file },
        }
    }

    #[must_use]
    pub fn engine(&self) -> &Arc<AsyncStorageEngine> {
        &self.engine
    }

    #[must_use]
    pub fn layout(&self) -> &ExpertLayoutTable {
        &self.layout
    }

    #[must_use]
    pub fn is_gguf_shards(&self) -> bool {
        matches!(self.kind, NvmeBackingKind::GgufShards { .. })
    }

    #[must_use]
    pub fn shard_file_count(&self) -> usize {
        match &self.kind {
            NvmeBackingKind::PrismV3 { .. } => 1,
            NvmeBackingKind::GgufShards { files, .. } => files.len(),
        }
    }

    #[must_use]
    pub fn contains_key(&self, key: ExpertKey) -> bool {
        match &self.kind {
            NvmeBackingKind::PrismV3 { .. } => {
                self.layout.get(key.layer_idx, key.expert_id).is_some()
            }
            NvmeBackingKind::GgufShards { entries, .. } => entries.contains_key(&key),
        }
    }

    #[must_use]
    pub fn storage_stats(&self) -> StorageIoStats {
        self.engine.stats()
    }

    fn next_layer_after(&self, layer_idx: u16) -> Option<u16> {
        let idx = self.sorted_layers.partition_point(|&l| l <= layer_idx);
        self.sorted_layers.get(idx).copied()
    }

    fn gguf_expert_payload_bytes(&self, key: ExpertKey) -> Option<usize> {
        match &self.kind {
            NvmeBackingKind::PrismV3 { .. } => self
                .layout
                .get(key.layer_idx, key.expert_id)
                .and_then(|s| usize::try_from(s.byte_len).ok()),
            NvmeBackingKind::GgufShards { entries, .. } => entries.get(&key).map(|e| {
                e.gate.byte_len + e.up.as_ref().map_or(0, |u| u.byte_len) + e.down.byte_len
            }),
        }
    }

    fn read_misses_direct(
        &self,
        keys: &[ExpertKey],
        priority: IoPriority,
        fail_fast_on_parked_gate: bool,
        tag_base: u64,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<LoadedNvmeExpert>, ReadMissesError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err(ReadMissesError::Cancelled);
        }
        match &self.kind {
            NvmeBackingKind::PrismV3 { file } => {
                let mut spans = Vec::with_capacity(keys.len());
                let mut buffers = Vec::with_capacity(keys.len());
                for &key in keys {
                    let span = self.layout.get(key.layer_idx, key.expert_id).ok_or_else(|| {
                        ReadMissesError::Infer(InferError::InvalidArtifact(format!(
                            "missing Prism v3 expert ({}, {})",
                            key.layer_idx, key.expert_id
                        )))
                    })?;
                    let len = usize::try_from(span.byte_len).map_err(|_| {
                        ReadMissesError::Infer(InferError::InvalidArtifact(
                            "expert blob byte_len overflow".to_owned(),
                        ))
                    })?;
                    let buf = AlignedIoBuffer::new(len)
                        .map_err(|e| ReadMissesError::Infer(InferError::Hal(e)))?;
                    spans.push(*span);
                    buffers.push(buf);
                }
                let mut batch: Vec<PrioritizedDirectReadItem<'_>> = spans
                    .iter()
                    .zip(buffers.iter_mut())
                    .enumerate()
                    .map(|(tag, (span, buf))| PrioritizedDirectReadItem {
                        file,
                        file_offset: span.file_offset,
                        dst: buf.as_mut_slice(),
                        user_tag: tag_base + tag as u64,
                        priority,
                    })
                    .collect();
                let outcomes = if fail_fast_on_parked_gate {
                    self.engine
                        .try_read_batch_direct_prioritized_cancellable(&mut batch, cancel)
                } else {
                    self.engine
                        .read_batch_direct_prioritized_cancellable(&mut batch, cancel)
                        .map_err(|err| {
                            if prism_hal::storage_io::is_cancelled_hal_error(&err) {
                                PrioritizedReadError::Cancelled
                            } else {
                                PrioritizedReadError::Hal(err)
                            }
                        })
                }
                .map_err(|e| match e {
                    PrioritizedReadError::ReadAheadBlockedByParked => {
                        ReadMissesError::ReadAheadBlockedByParked
                    }
                    PrioritizedReadError::Cancelled => ReadMissesError::Cancelled,
                    PrioritizedReadError::Hal(err) => ReadMissesError::Infer(InferError::Hal(err)),
                })?;
                drop(batch);

                Ok(keys
                    .iter()
                    .copied()
                    .zip(spans)
                    .zip(buffers.into_iter().zip(outcomes))
                    .map(|((key, span), (buf, out))| LoadedNvmeExpert {
                        key,
                        nvme_bytes_read: out.bytes_read as u64,
                        payload: RamInsertPayload {
                            ggml_type: span.ggml_type,
                            gate_bytes: span.gate_bytes,
                            up_bytes: span.up_bytes,
                            down_bytes: span.down_bytes,
                            buffer: Arc::new(buf),
                            gguf_meta: None,
                        },
                    })
                    .collect())
            }
            NvmeBackingKind::GgufShards { files, entries } => {
                struct SpanJob {
                    expert_slot: usize,
                    shard_idx: usize,
                    win: AlignedWindow,
                    byte_len: usize,
                }
                struct ExpertAssembler<'a> {
                    key: ExpertKey,
                    entry: &'a IndexedGgufExpert,
                    gate_job: usize,
                    up_job: Option<usize>,
                    down_job: usize,
                }

                let mut jobs: Vec<SpanJob> = Vec::with_capacity(keys.len() * 3);
                let mut buffers: Vec<AlignedIoBuffer> = Vec::with_capacity(keys.len() * 3);
                let mut assemblers: Vec<ExpertAssembler<'_>> = Vec::with_capacity(keys.len());

                let mut push_job = |expert_slot: usize,
                                    span: &IndexedTensorSpan|
                 -> Result<usize, ReadMissesError> {
                    let file_len = files[span.shard_idx].file_len();
                    let win = compute_aligned_window(span.file_offset, span.byte_len, file_len)
                        .map_err(ReadMissesError::Infer)?;
                    let buf = AlignedIoBuffer::new(win.aligned_len)
                        .map_err(|e| ReadMissesError::Infer(InferError::Hal(e)))?;
                    let job_idx = jobs.len();
                    jobs.push(SpanJob {
                        expert_slot,
                        shard_idx: span.shard_idx,
                        win,
                        byte_len: span.byte_len,
                    });
                    buffers.push(buf);
                    Ok(job_idx)
                };

                for (slot, &key) in keys.iter().enumerate() {
                    let entry = entries.get(&key).ok_or_else(|| {
                        ReadMissesError::Infer(InferError::InvalidArtifact(format!(
                            "missing GGUF expert ({}, {})",
                            key.layer_idx, key.expert_id
                        )))
                    })?;
                    let gate_job = push_job(slot, &entry.gate)?;
                    let up_job = match &entry.up {
                        Some(u) => Some(push_job(slot, u)?),
                        None => None,
                    };
                    let down_job = push_job(slot, &entry.down)?;
                    assemblers.push(ExpertAssembler {
                        key,
                        entry,
                        gate_job,
                        up_job,
                        down_job,
                    });
                }

                let mut batch: Vec<PrioritizedDirectReadItem<'_>> = jobs
                    .iter()
                    .zip(buffers.iter_mut())
                    .enumerate()
                    .map(|(tag, (job, buf))| PrioritizedDirectReadItem {
                        file: &files[job.shard_idx],
                        file_offset: job.win.aligned_off,
                        dst: buf.as_mut_slice(),
                        user_tag: tag_base + tag as u64,
                        priority,
                    })
                    .collect();

                let outcomes = if fail_fast_on_parked_gate {
                    self.engine
                        .try_read_batch_direct_prioritized_cancellable(&mut batch, cancel)
                } else {
                    self.engine
                        .read_batch_direct_prioritized_cancellable(&mut batch, cancel)
                        .map_err(|err| {
                            if prism_hal::storage_io::is_cancelled_hal_error(&err) {
                                PrioritizedReadError::Cancelled
                            } else {
                                PrioritizedReadError::Hal(err)
                            }
                        })
                }
                .map_err(|e| match e {
                    PrioritizedReadError::ReadAheadBlockedByParked => {
                        ReadMissesError::ReadAheadBlockedByParked
                    }
                    PrioritizedReadError::Cancelled => ReadMissesError::Cancelled,
                    PrioritizedReadError::Hal(err) => ReadMissesError::Infer(InferError::Hal(err)),
                })?;
                drop(batch);

                let mut per_expert_bytes = vec![0u64; assemblers.len()];
                for (job, out) in jobs.iter().zip(outcomes.iter()) {
                    let readable = out.bytes_read.min(job.win.valid_bytes_cap);
                    let end = job.win.head_skip.checked_add(job.byte_len);
                    if end.is_none_or(|e| e > readable) {
                        return Err(ReadMissesError::Infer(InferError::InvalidArtifact(format!(
                            "short Direct-IO read on GGUF shard {}: got {readable} bytes, need {}..+{}",
                            files[job.shard_idx].path().display(),
                            job.win.head_skip,
                            job.byte_len
                        ))));
                    }
                    per_expert_bytes[job.expert_slot] =
                        per_expert_bytes[job.expert_slot].saturating_add(out.bytes_read as u64);
                }

                let mut loaded = Vec::with_capacity(assemblers.len());
                for (slot, asm) in assemblers.into_iter().enumerate() {
                    let g_job = &jobs[asm.gate_job];
                    let g_slice = &buffers[asm.gate_job].as_slice()
                        [g_job.win.head_skip..g_job.win.head_skip + g_job.byte_len];
                    let u_slice: &[u8] = match asm.up_job {
                        Some(uj) => {
                            let u_job = &jobs[uj];
                            &buffers[uj].as_slice()
                                [u_job.win.head_skip..u_job.win.head_skip + u_job.byte_len]
                        }
                        None => &[],
                    };
                    let d_job = &jobs[asm.down_job];
                    let d_slice = &buffers[asm.down_job].as_slice()
                        [d_job.win.head_skip..d_job.win.head_skip + d_job.byte_len];

                    let payload_len = g_slice.len() + u_slice.len() + d_slice.len();
                    let mut out_buf = AlignedIoBuffer::new(payload_len)
                        .map_err(|e| ReadMissesError::Infer(InferError::Hal(e)))?;
                    let dst = out_buf.as_mut_slice();
                    dst[..g_slice.len()].copy_from_slice(g_slice);
                    dst[g_slice.len()..g_slice.len() + u_slice.len()].copy_from_slice(u_slice);
                    dst[g_slice.len() + u_slice.len()..payload_len].copy_from_slice(d_slice);

                    loaded.push(LoadedNvmeExpert {
                        key: asm.key,
                        nvme_bytes_read: per_expert_bytes[slot],
                        payload: RamInsertPayload {
                            ggml_type: asm.entry.gate.quant_kind.ggml_type_id(),
                            gate_bytes: g_slice.len() as u64,
                            up_bytes: u_slice.len() as u64,
                            down_bytes: d_slice.len() as u64,
                            buffer: Arc::new(out_buf),
                            gguf_meta: Some(RamGgufMeta::from_indexed(asm.entry)),
                        },
                    });
                }
                Ok(loaded)
            }
        }
    }
}

struct RamExpertEntry {
    last_used_tick: u64,
    ggml_type: u32,
    gate_bytes: u64,
    up_bytes: u64,
    down_bytes: u64,
    buffer: Arc<AlignedIoBuffer>,
    gguf_meta: Option<RamGgufMeta>,
}

impl RamExpertEntry {
    fn to_cached_gguf(&self) -> Option<CachedGgufExpert> {
        let meta = self.gguf_meta.as_ref()?;
        Some(CachedGgufExpert {
            gate_kind: meta.gate_kind,
            gate_out_dim: meta.gate_out_dim,
            gate_in_dim: meta.gate_in_dim,
            gate_bytes: usize::try_from(self.gate_bytes).ok()?,
            up_kind: meta.up_kind,
            up_out_dim: meta.up_out_dim,
            up_in_dim: meta.up_in_dim,
            up_bytes: usize::try_from(self.up_bytes).ok()?,
            down_kind: meta.down_kind,
            down_out_dim: meta.down_out_dim,
            down_in_dim: meta.down_in_dim,
            down_bytes: usize::try_from(self.down_bytes).ok()?,
            gate_bias: meta.gate_bias.clone(),
            up_bias: meta.up_bias.clone(),
            down_bias: meta.down_bias.clone(),
            buffer: Arc::clone(&self.buffer),
        })
    }
}

/// Resolution outcome for one requested expert in [`TieredExpertPool::resolve_experts_step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertTierHit {
    Tier1Vram {
        slot_idx: usize,
    },
    Tier2Ram {
        promoted_vram_slot: Option<usize>,
    },
    Tier3NvmeDirectIo {
        bytes_read: u64,
        promoted_vram_slot: Option<usize>,
    },
    MissUnbacked,
}

/// Step-level resolution output including pin lease handle and selected 3-way cold lane.
#[derive(Debug)]
pub struct TieredResolveStep {
    pub hits: Vec<ExpertTierHit>,
    pub pin_handle: PinnedStepHandle,
    pub cold_lane: ColdExpertDispatchLane,
    pub tier1_hits: usize,
    pub tier2_hits: usize,
    pub tier3_nvme_reads: usize,
    pub nvme_bytes_read: u64,
}

/// Cumulative telemetry snapshot for [`TieredExpertPool`].
#[derive(Debug, Clone, PartialEq)]
pub struct TieredPoolStats {
    pub vram_resident: usize,
    pub vram_capacity: usize,
    pub ram_resident: usize,
    pub ram_capacity: usize,
    pub tier1_hits: u64,
    pub tier2_hits: u64,
    pub tier3_nvme_reads: u64,
    pub nvme_bytes_read: u64,
    pub prefetched_count: u64,
    pub prefetch_used_count: u64,
    pub invalid_prefetch_ratio: f64,
    pub prefetch_depth: u32,
    pub lookahead_degraded: bool,
    pub storage_stats: Option<StorageIoStats>,
}

// `TieredPressureShrinkOutcome` and `AsyncGgufPrefetcher` live in `prefetcher.rs`.

/// Unified 3-Tier Expert Pool:
/// Tier-1 VRAM W-TinyLFU (`ExpertCachePool`) -> Tier-2 RAM -> Tier-3 NVMe `AsyncStorageEngine`.
pub struct TieredExpertPool {
    vram: ExpertCachePool,
    ram_capacity: usize,
    max_ram_capacity: usize,
    ram_byte_budget: Option<usize>,
    max_ram_byte_budget: Option<usize>,
    bytes_per_expert: u64,
    ram_slots: HashMap<ExpertKey, RamExpertEntry>,
    ram_tick: u64,
    nvme: Option<Arc<NvmeExpertBacking>>,
    has_host_ram_cpu_winner: bool,
    is_unified_memory: bool,
    lookahead_cfg: AdaptiveLookaheadConfig,
    prefetch_depth: u32,
    lookahead_degraded: bool,
    degradation_reason: Option<String>,
    prefetched_count: u64,
    prefetch_used_count: u64,
    unused_prefetches: HashSet<ExpertKey>,
    heat_counts: HashMap<ExpertKey, u64>,
    layer_recent_experts: HashMap<u16, Vec<u16>>,
    in_flight_prefetch_keys: HashMap<ExpertKey, u64>,
    in_flight_speculative_keys: HashSet<ExpertKey>,
    in_flight_exact_keys: HashSet<ExpertKey>,
    next_prefetch_epoch: u64,
    superseded_in_flight_prefetches: HashSet<ExpertKey>,
    speculative_guard: SpeculativePrefetchGuard,
    in_flight_coalesced_hits: u64,
    async_prefetcher: Option<AsyncGgufPrefetcher>,
    prefetch_io_errors: u64,
    consecutive_prefetch_io_errors: u32,
    prefetch_blocked_skips: u64,
    read_ahead_paused: bool,
    pressure_baseline_resident_bytes: Option<usize>,
    tier1_hits: u64,
    tier2_hits: u64,
    tier3_nvme_reads: u64,
    nvme_bytes_read: u64,
}

impl TieredExpertPool {
    #[must_use]
    pub fn new(vram_slots: usize, ram_capacity: usize, bytes_per_expert: u64) -> Self {
        let cfg = AdaptiveLookaheadConfig::default();
        let initial_depth = if vram_slots > 0 || ram_capacity > 0 {
            cfg.initial_prefetch_depth
        } else {
            0
        };
        Self {
            vram: ExpertCachePool::with_expert_bytes(vram_slots, bytes_per_expert),
            ram_capacity,
            max_ram_capacity: ram_capacity,
            ram_byte_budget: None,
            max_ram_byte_budget: None,
            bytes_per_expert,
            ram_slots: HashMap::with_capacity(ram_capacity.min(4096)),
            ram_tick: 0,
            nvme: None,
            has_host_ram_cpu_winner: true,
            is_unified_memory: false,
            lookahead_cfg: cfg,
            prefetch_depth: initial_depth,
            lookahead_degraded: false,
            degradation_reason: None,
            prefetched_count: 0,
            prefetch_used_count: 0,
            unused_prefetches: HashSet::new(),
            heat_counts: HashMap::new(),
            layer_recent_experts: HashMap::new(),
            in_flight_prefetch_keys: HashMap::new(),
            in_flight_speculative_keys: HashSet::new(),
            in_flight_exact_keys: HashSet::new(),
            next_prefetch_epoch: 1,
            superseded_in_flight_prefetches: HashSet::new(),
            speculative_guard: SpeculativePrefetchGuard::default(),
            in_flight_coalesced_hits: 0,
            async_prefetcher: None,
            prefetch_io_errors: 0,
            consecutive_prefetch_io_errors: 0,
            prefetch_blocked_skips: 0,
            read_ahead_paused: false,
            pressure_baseline_resident_bytes: None,
            tier1_hits: 0,
            tier2_hits: 0,
            tier3_nvme_reads: 0,
            nvme_bytes_read: 0,
        }
    }

    #[must_use]
    pub fn with_nvme(
        vram_slots: usize,
        ram_capacity: usize,
        bytes_per_expert: u64,
        nvme: NvmeExpertBacking,
    ) -> Self {
        let mut pool = Self::new(vram_slots, ram_capacity, bytes_per_expert);
        pool.nvme = Some(Arc::new(nvme));
        pool
    }

    /// Creates a [`TieredExpertPool`] enforcing a strict RAM byte ceiling `ram_byte_budget`
    /// without a Direct-IO backing (e.g. mmap fallback).
    #[must_use]
    pub fn new_with_ram_byte_budget(
        vram_slots: usize,
        ram_byte_budget: usize,
        bytes_per_expert: u64,
    ) -> Self {
        let slot_cap = if ram_byte_budget == 0 {
            0
        } else if bytes_per_expert > 0 {
            let unit = usize::try_from(bytes_per_expert).unwrap_or(usize::MAX).max(1);
            (ram_byte_budget / unit).max(1)
        } else {
            usize::MAX
        };
        let mut pool = Self::new(vram_slots, slot_cap, bytes_per_expert);
        pool.ram_byte_budget = Some(ram_byte_budget);
        pool.max_ram_byte_budget = Some(ram_byte_budget);
        if ram_byte_budget > 0 && pool.prefetch_depth == 0 {
            pool.prefetch_depth = pool.lookahead_cfg.initial_prefetch_depth;
        }
        pool
    }

    /// Creates a [`TieredExpertPool`] enforcing a strict RAM byte ceiling `ram_byte_budget`
    /// backed by NVMe Direct-IO (`NvmeExpertBacking`).
    #[must_use]
    pub fn with_nvme_byte_budget(
        vram_slots: usize,
        ram_byte_budget: usize,
        bytes_per_expert: u64,
        nvme: NvmeExpertBacking,
    ) -> Self {
        let mut pool = Self::new_with_ram_byte_budget(vram_slots, ram_byte_budget, bytes_per_expert);
        pool.nvme = Some(Arc::new(nvme));
        pool
    }

    #[must_use]
    pub const fn ram_byte_budget(&self) -> Option<usize> {
        self.ram_byte_budget
    }

    pub fn set_host_topology(&mut self, has_host_ram_cpu_winner: bool, is_unified_memory: bool) {
        self.has_host_ram_cpu_winner = has_host_ram_cpu_winner;
        self.is_unified_memory = is_unified_memory;
    }

    pub fn set_lookahead_config(&mut self, cfg: AdaptiveLookaheadConfig) {
        self.lookahead_cfg = cfg;
        if !self.lookahead_degraded {
            self.prefetch_depth = cfg.initial_prefetch_depth;
        }
    }

    #[must_use]
    pub fn vram_pool(&self) -> &ExpertCachePool {
        &self.vram
    }

    #[must_use]
    pub fn vram_pool_mut(&mut self) -> &mut ExpertCachePool {
        &mut self.vram
    }

    #[must_use]
    pub fn nvme_backing(&self) -> Option<&NvmeExpertBacking> {
        self.nvme.as_deref()
    }

    #[must_use]
    pub fn ram_contains(&self, key: ExpertKey) -> bool {
        self.ram_slots.contains_key(&key)
    }

    #[must_use]
    pub fn ram_resident_count(&self) -> usize {
        self.ram_slots.len()
    }

    #[must_use]
    pub const fn ram_capacity(&self) -> usize {
        self.ram_capacity
    }

    #[must_use]
    pub const fn max_ram_capacity(&self) -> usize {
        self.max_ram_capacity
    }

    #[must_use]
    pub fn ram_used_bytes(&self) -> usize {
        self.ram_slots
            .values()
            .map(|e| e.buffer.as_slice().len())
            .sum()
    }

    /// Physical host RAM bytes held in Tier-2 RAM expert slots (`AlignedIoBuffer` backing).
    #[must_use]
    pub fn ram_resident_bytes(&self) -> usize {
        self.ram_used_bytes()
    }

    #[must_use]
    pub const fn is_read_ahead_paused(&self) -> bool {
        self.read_ahead_paused
    }

    /// Pauses Tier-3 -> Tier-2 lookahead prefetching, cancels any queued/in-flight
    /// `AsyncGgufPrefetcher` and volume `ReadAhead` I/O, and drops unconsumed buffers.
    pub fn pause_and_cancel_read_ahead(&mut self) -> usize {
        self.read_ahead_paused = true;
        let dropped_bytes = self
            .async_prefetcher
            .as_ref()
            .map_or(0, AsyncGgufPrefetcher::cancel_and_purge);
        self.in_flight_prefetch_keys.clear();
        self.in_flight_speculative_keys.clear();
        self.in_flight_exact_keys.clear();
        self.superseded_in_flight_prefetches.clear();
        self.next_prefetch_epoch = self.next_prefetch_epoch.wrapping_add(1).max(1);
        if let Some(nvme) = &self.nvme {
            nvme.engine().pause_read_ahead(true);
        }
        dropped_bytes
    }

    /// Resumes Tier-3 -> Tier-2 lookahead prefetching after memory pressure stabilizes.
    pub fn resume_read_ahead(&mut self) {
        self.read_ahead_paused = false;
        if let Some(prefetcher) = &mut self.async_prefetcher {
            prefetcher.resume();
        }
        if let Some(nvme) = &self.nvme {
            nvme.engine().pause_read_ahead(false);
        }
    }

    #[must_use]
    fn current_budget_bytes(&self) -> usize {
        if let Some(ram_budget) = self.ram_byte_budget {
            let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
            let vram_budget = if self.bytes_per_expert > 0 {
                self.vram.capacity().saturating_mul(unit)
            } else {
                self.vram_used_bytes()
            };
            return vram_budget.saturating_add(ram_budget);
        }
        if self.bytes_per_expert > 0 {
            let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
            self.vram
                .capacity()
                .saturating_add(self.ram_capacity)
                .saturating_mul(unit)
        } else {
            self.total_used_bytes()
        }
    }

    #[must_use]
    pub fn vram_used_bytes(&self) -> usize {
        usize::try_from(self.vram.resident_bytes()).unwrap_or(usize::MAX)
    }

    #[must_use]
    pub fn total_used_bytes(&self) -> usize {
        self.vram_used_bytes().saturating_add(self.ram_used_bytes())
    }

    #[must_use]
    pub fn full_budget_bytes(&self) -> usize {
        if let Some(max_ram_bytes) = self.max_ram_byte_budget {
            let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
            return self
                .vram
                .max_capacity()
                .saturating_mul(unit)
                .saturating_add(max_ram_bytes);
        }
        if self.bytes_per_expert == 0 {
            return self.total_used_bytes();
        }
        let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
        self.vram
            .max_capacity()
            .saturating_add(self.max_ram_capacity)
            .saturating_mul(unit)
    }

    /// Shrinks Tier-2 RAM and Tier-1 VRAM expert caches to fit `target_bytes` at a safe
    /// step boundary, evicting coldest unpinned experts first and returning real freed bytes.
    pub fn shrink_to_budget_bytes(&mut self, target_bytes: usize) -> usize {
        let outcome = self.shrink_to_budget_bytes_detailed(target_bytes, target_bytes);
        outcome
            .physical_ram_freed_bytes
            .saturating_add(outcome.logical_vram_evicted_bytes)
    }

    fn shrink_to_budget_bytes_detailed(
        &mut self,
        ceiling_bytes: usize,
        resident_target_bytes: usize,
    ) -> TieredPressureShrinkOutcome {
        let mut outcome = TieredPressureShrinkOutcome::default();

        while self.total_used_bytes() > resident_target_bytes {
            match self.evict_coldest_unpinned_ram_entry_reclaimed() {
                Some(reclaimed) => {
                    outcome.physical_ram_freed_bytes =
                        outcome.physical_ram_freed_bytes.saturating_add(reclaimed);
                }
                None => break,
            }
        }

        let vram_target = ceiling_bytes
            .min(resident_target_bytes)
            .saturating_sub(self.ram_used_bytes());
        let vram_evicted = self.vram.shrink_to_budget_bytes(vram_target);
        outcome.logical_vram_evicted_bytes =
            outcome.logical_vram_evicted_bytes.saturating_add(vram_evicted);

        if self.ram_byte_budget.is_some() {
            let ram_target = ceiling_bytes.saturating_sub(self.vram_used_bytes());
            self.ram_byte_budget = Some(ram_target);
        }

        if self.bytes_per_expert > 0 {
            let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
            let total_slot_budget = ceiling_bytes / unit;
            let ram_budget = total_slot_budget
                .saturating_sub(self.vram.capacity())
                .min(self.max_ram_capacity);
            self.ram_capacity = ram_budget;
            while self.ram_slots.len() > self.ram_capacity {
                match self.evict_coldest_unpinned_ram_entry_reclaimed() {
                    Some(reclaimed) => {
                        outcome.physical_ram_freed_bytes =
                            outcome.physical_ram_freed_bytes.saturating_add(reclaimed);
                    }
                    None => break,
                }
            }
        } else if ceiling_bytes == 0 {
            self.ram_capacity = 0;
        }

        if self.ram_slots.capacity() > self.ram_slots.len().saturating_mul(2).max(16) {
            self.ram_slots.shrink_to_fit();
        }
        outcome
    }

    /// Applies an OS memory pressure ratio in `[0.0, 1.0]` relative to `full_budget_bytes`,
    /// returning a breakdown distinguishing physically freed Tier-2 RAM buffers from
    /// metadata-only Tier-1 VRAM slot evictions.
    pub fn apply_memory_pressure_ratio_detailed(
        &mut self,
        ratio: f64,
    ) -> TieredPressureShrinkOutcome {
        let clamped = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let full_bytes = self.full_budget_bytes().max(self.total_used_bytes());
        let ceiling_target = ((full_bytes as f64) * clamped).floor() as usize;
        let current_budget = self.current_budget_bytes();

        if clamped >= 1.0 - 1e-9 {
            self.pressure_baseline_resident_bytes = None;
            let _ = self.restore_budget_bytes(full_bytes);
            self.resume_read_ahead();
            return TieredPressureShrinkOutcome::default();
        }

        if ceiling_target > current_budget {
            let _ = self.restore_budget_bytes(ceiling_target);
            if clamped >= 0.70 {
                self.resume_read_ahead();
            }
            return TieredPressureShrinkOutcome::default();
        }

        let prefetch_dropped = self.pause_and_cancel_read_ahead();
        let resident_now = self.total_used_bytes();
        let baseline = self
            .pressure_baseline_resident_bytes
            .unwrap_or(resident_now)
            .max(resident_now);
        self.pressure_baseline_resident_bytes = Some(baseline);
        let resident_target = ((baseline as f64) * clamped).floor() as usize;
        let shrink_target = ceiling_target.min(resident_target);

        let mut outcome = self.shrink_to_budget_bytes_detailed(ceiling_target, shrink_target);
        outcome.prefetch_buffers_dropped_bytes = prefetch_dropped;
        outcome.physical_ram_freed_bytes = outcome
            .physical_ram_freed_bytes
            .saturating_add(prefetch_dropped);
        outcome
    }

    /// Applies an OS memory pressure ratio in `[0.0, 1.0]` relative to `full_budget_bytes`.
    pub fn apply_memory_pressure_ratio(&mut self, ratio: f64) -> usize {
        let outcome = self.apply_memory_pressure_ratio_detailed(ratio);
        outcome
            .physical_ram_freed_bytes
            .saturating_add(outcome.logical_vram_evicted_bytes)
    }

    /// Restores Tier-1 VRAM and Tier-2 RAM expert capacity up to `full_budget_bytes`
    /// after OS memory pressure recedes, permitting smooth refill on subsequent steps.
    pub fn restore_budget_bytes(&mut self, full_budget_bytes: usize) -> usize {
        if let Some(max_b) = self.max_ram_byte_budget {
            let _ = self.vram.restore_budget_bytes(full_budget_bytes);
            let ram_target = full_budget_bytes
                .saturating_sub(self.vram_used_bytes())
                .min(max_b);
            self.ram_byte_budget = Some(ram_target);
            self.ram_capacity = self.max_ram_capacity;
            return self.vram_used_bytes().saturating_add(ram_target);
        }
        if self.bytes_per_expert > 0 {
            let unit = usize::try_from(self.bytes_per_expert).unwrap_or(usize::MAX);
            let max_total_slots = self.vram.max_capacity().saturating_add(self.max_ram_capacity);
            let total_slots = (full_budget_bytes / unit).min(max_total_slots);
            let target_vram = total_slots.min(self.vram.max_capacity());
            let target_ram = total_slots
                .saturating_sub(target_vram)
                .min(self.max_ram_capacity);
            let _ = self
                .vram
                .restore_budget_bytes(target_vram.saturating_mul(unit));
            if target_ram > self.ram_capacity {
                self.ram_capacity = target_ram;
            }
            return self
                .vram
                .capacity()
                .saturating_add(self.ram_capacity)
                .saturating_mul(unit);
        }
        if full_budget_bytes > 0 {
            let _ = self.vram.restore_budget_bytes(full_budget_bytes);
            self.ram_capacity = self.max_ram_capacity;
        }
        self.total_used_bytes()
    }

    fn ram_used_bytes_excluding(&self, skip_key: ExpertKey) -> usize {
        self.ram_slots
            .iter()
            .filter(|(k, _)| **k != skip_key)
            .map(|(_, e)| e.buffer.as_slice().len())
            .sum()
    }

    fn evict_lru_unpinned_ram_entry(&mut self, skip_key: Option<ExpertKey>) -> bool {
        let victim = self
            .ram_slots
            .iter()
            .filter(|(k, _)| Some(**k) != skip_key && !self.vram.is_key_pinned(**k))
            .min_by_key(|(_, v)| v.last_used_tick)
            .map(|(&k, _)| k);
        let Some(victim_key) = victim else {
            return false;
        };
        self.ram_slots.remove(&victim_key);
        self.unused_prefetches.remove(&victim_key);
        self.speculative_guard.on_key_evicted(victim_key);
        true
    }

    fn evict_coldest_unpinned_ram_entry_reclaimed(&mut self) -> Option<usize> {
        let victim = self
            .ram_slots
            .iter()
            .filter(|(key, _)| !self.vram.is_key_pinned(**key))
            .min_by_key(|(key, entry)| {
                let shared_elsewhere = u8::from(Arc::strong_count(&entry.buffer) > 1);
                let heat = self.heat_counts.get(key).copied().unwrap_or(0);
                let freq = self.vram.frequency_estimate(**key);
                (shared_elsewhere, heat, freq, entry.last_used_tick)
            })
            .map(|(&k, _)| k)?;
        self.unused_prefetches.remove(&victim);
        self.speculative_guard.on_key_evicted(victim);
        let removed = self.ram_slots.remove(&victim)?;
        let len = removed.buffer.as_slice().len();
        if Arc::try_unwrap(removed.buffer).is_ok() {
            Some(len)
        } else {
            Some(0)
        }
    }

    #[must_use]
    pub fn ram_expert_payload(&self, key: ExpertKey) -> Option<&[u8]> {
        let entry = self.ram_slots.get(&key)?;
        let payload_len = usize::try_from(
            entry
                .gate_bytes
                .saturating_add(entry.up_bytes)
                .saturating_add(entry.down_bytes),
        )
        .ok()?;
        entry.buffer.as_slice().get(..payload_len)
    }

    #[must_use]
    pub fn ram_expert_meta(&self, key: ExpertKey) -> Option<(u32, u64, u64, u64)> {
        self.ram_slots
            .get(&key)
            .map(|e| (e.ggml_type, e.gate_bytes, e.up_bytes, e.down_bytes))
    }

    /// Inserts an expert payload directly into Tier-2 RAM (evicting oldest RAM slot if full).
    pub fn insert_ram_expert(
        &mut self,
        key: ExpertKey,
        ggml_type: u32,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Result<(), InferError> {
        let payload_len = gate.len() + up.len() + down.len();
        let alloc_len = payload_len.max(PRISM_STORAGE_ALIGN_BYTES);
        let mut buf = AlignedIoBuffer::new(alloc_len)?;
        let dst = buf.as_mut_slice();
        dst[..gate.len()].copy_from_slice(gate);
        dst[gate.len()..gate.len() + up.len()].copy_from_slice(up);
        dst[gate.len() + up.len()..payload_len].copy_from_slice(down);
        self.insert_ram_buffer(
            key,
            RamInsertPayload {
                ggml_type,
                gate_bytes: gate.len() as u64,
                up_bytes: up.len() as u64,
                down_bytes: down.len() as u64,
                buffer: Arc::new(buf),
                gguf_meta: None,
            },
        );
        Ok(())
    }

    /// Returns a RAM-cached GGUF expert handle on hit, refreshing its LRU tick and hit counter.
    pub fn get_cached_gguf_expert(&mut self, key: ExpertKey) -> Option<CachedGgufExpert> {
        self.ram_tick = self.ram_tick.wrapping_add(1);
        let now_tick = self.ram_tick;
        let h = self.heat_counts.entry(key).or_insert(0);
        *h = h.saturating_add(1);
        if self.unused_prefetches.remove(&key) {
            self.prefetch_used_count = self
                .prefetch_used_count
                .saturating_add(1)
                .min(self.prefetched_count);
        }
        if self.speculative_guard.pending_keys.remove(&key) {
            self.speculative_guard.record_outcome(true);
        }
        let cached = {
            let entry = self.ram_slots.get_mut(&key)?;
            entry.last_used_tick = now_tick;
            entry.to_cached_gguf()?
        };
        self.tier2_hits = self.tier2_hits.saturating_add(1);
        Some(cached)
    }

    /// Inserts a GGUF expert payload loaded via fallback mmap slice read into the RAM LRU pool
    /// (respecting `ram_byte_budget` strictly) and returns a [`CachedGgufExpert`] handle.
    pub fn insert_gguf_expert_cached(
        &mut self,
        key: ExpertKey,
        entry: &GgufExpertDiskEntry,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Result<CachedGgufExpert, InferError> {
        let cached = CachedGgufExpert::from_raw_slices(entry, gate, up, down)?;
        let payload = RamInsertPayload {
            ggml_type: entry.gate.quant_kind.ggml_type_id(),
            gate_bytes: gate.len() as u64,
            up_bytes: up.len() as u64,
            down_bytes: down.len() as u64,
            buffer: Arc::clone(&cached.buffer),
            gguf_meta: Some(RamGgufMeta::from_disk_entry(entry)),
        };
        self.insert_ram_buffer(key, payload);
        Ok(cached)
    }

    fn insert_ram_buffer(&mut self, key: ExpertKey, payload: RamInsertPayload) {
        if self.ram_capacity == 0 || self.ram_byte_budget == Some(0) {
            return;
        }
        let new_bytes = payload.buffer.as_slice().len();
        if let Some(budget) = self.ram_byte_budget
            && new_bytes > budget
        {
            return;
        }
        self.ram_tick = self.ram_tick.wrapping_add(1);
        while !self.ram_slots.contains_key(&key) && self.ram_slots.len() >= self.ram_capacity {
            if !self.evict_lru_unpinned_ram_entry(None) {
                return;
            }
        }
        if let Some(budget) = self.ram_byte_budget {
            while self.ram_used_bytes_excluding(key).saturating_add(new_bytes) > budget {
                if !self.evict_lru_unpinned_ram_entry(Some(key)) {
                    return;
                }
            }
        }
        self.ram_slots.insert(
            key,
            RamExpertEntry {
                last_used_tick: self.ram_tick,
                ggml_type: payload.ggml_type,
                gate_bytes: payload.gate_bytes,
                up_bytes: payload.up_bytes,
                down_bytes: payload.down_bytes,
                buffer: payload.buffer,
                gguf_meta: payload.gguf_meta,
            },
        );
    }

    #[must_use]
    pub const fn prefetched_count(&self) -> u64 {
        self.prefetched_count
    }

    #[must_use]
    pub const fn prefetch_used_count(&self) -> u64 {
        self.prefetch_used_count
    }

    #[must_use]
    pub const fn prefetch_depth(&self) -> u32 {
        self.prefetch_depth
    }

    #[must_use]
    pub const fn is_lookahead_degraded(&self) -> bool {
        self.lookahead_degraded
    }

    #[must_use]
    pub fn degradation_reason(&self) -> Option<&str> {
        self.degradation_reason.as_deref()
    }

    #[must_use]
    pub const fn prefetch_io_errors(&self) -> u64 {
        self.prefetch_io_errors
    }

    #[must_use]
    pub const fn consecutive_prefetch_io_errors(&self) -> u32 {
        self.consecutive_prefetch_io_errors
    }

    #[must_use]
    pub const fn prefetch_blocked_skips(&self) -> u64 {
        self.prefetch_blocked_skips
    }

    #[must_use]
    pub fn prefetch_in_flight_bytes(&self) -> usize {
        self.async_prefetcher
            .as_ref()
            .map_or(0, |p| p.pending_bytes().0)
    }

    #[must_use]
    pub fn prefetch_completed_bytes(&self) -> usize {
        self.async_prefetcher
            .as_ref()
            .map_or(0, |p| p.pending_bytes().1)
    }

    #[must_use]
    pub fn prefetch_completed_batch_count(&self) -> usize {
        self.async_prefetcher
            .as_ref()
            .map_or(0, AsyncGgufPrefetcher::completed_len)
    }

    #[must_use]
    pub fn invalid_prefetch_ratio(&self) -> f64 {
        if self.prefetched_count == 0 {
            return 0.0;
        }
        let unused = self.prefetched_count.saturating_sub(self.prefetch_used_count);
        (unused as f64 / self.prefetched_count as f64).clamp(0.0, 1.0)
    }

    #[must_use]
    pub fn route_cold_lane(
        &self,
        miss_count: usize,
        batch_tokens: usize,
        expert_in_ram: bool,
        is_prompt_group: bool,
    ) -> ColdExpertDispatchLane {
        select_cold_expert_dispatch_lane(ColdExpertRouteQuery {
            miss_count,
            batch_tokens,
            expert_in_ram,
            is_prompt_group,
            has_host_ram_cpu_winner: self.has_host_ram_cpu_winner,
            is_unified_memory: self.is_unified_memory,
        })
    }

    #[must_use]
    pub const fn in_flight_coalesced_hits(&self) -> u64 {
        self.in_flight_coalesced_hits
    }

    #[must_use]
    pub fn speculative_window_hit_rate(&self) -> f64 {
        self.speculative_guard.hit_rate()
    }

    #[must_use]
    pub const fn speculative_backoff_remaining(&self) -> u32 {
        self.speculative_guard.backoff_remaining_steps
    }

    /// Resolves Top-K GGUF experts through Tier-2 RAM LRU -> Tier-3 NVMe Direct-IO (`IoPriority::DueParked`),
    /// coalescing any matching in-flight async prefetches before issuing Direct-IO so duplicate reads are eliminated.
    pub fn resolve_gguf_experts_step(
        &mut self,
        layer_idx: u16,
        expert_ids: &[u16],
    ) -> Result<Vec<Option<CachedGgufExpert>>, InferError> {
        let _ = self.drain_completed_gguf_prefetches();
        self.record_layer_hot_experts(layer_idx, expert_ids);

        // Coalesce with any matching in-flight async prefetch batch via Condvar wait (zero sleep polling)
        // so we never issue duplicate Direct-IO for an expert already being read by the background worker.
        let mut in_flight_needed: Vec<ExpertKey> = Vec::new();
        for &eid in expert_ids {
            let key = ExpertKey {
                layer_idx,
                expert_id: eid,
            };
            if !self.ram_slots.contains_key(&key)
                && self.in_flight_prefetch_keys.contains_key(&key)
                && !in_flight_needed.contains(&key)
            {
                in_flight_needed.push(key);
            }
        }
        if !in_flight_needed.is_empty()
            && let Some(completed) = self
                .async_prefetcher
                .as_ref()
                .map(|p| p.wait_for_in_flight_matching(&in_flight_needed))
            && !completed.is_empty()
        {
            let needed_set: HashSet<ExpertKey> = in_flight_needed.iter().copied().collect();
            let _ = self.apply_completed_gguf_prefetches(completed, Some(&needed_set));
        }

        self.ram_tick = self.ram_tick.wrapping_add(1);
        let now_tick = self.ram_tick;

        let mut results: Vec<Option<CachedGgufExpert>> = vec![None; expert_ids.len()];
        let mut miss_slots: Vec<(usize, ExpertKey)> = Vec::new();
        let mut unique_miss_keys: Vec<ExpertKey> = Vec::new();

        for (idx, &eid) in expert_ids.iter().enumerate() {
            let key = ExpertKey {
                layer_idx,
                expert_id: eid,
            };
            let h = self.heat_counts.entry(key).or_insert(0);
            *h = h.saturating_add(1);
            if self.unused_prefetches.remove(&key) {
                self.prefetch_used_count = self
                    .prefetch_used_count
                    .saturating_add(1)
                    .min(self.prefetched_count);
            }
            if self.speculative_guard.pending_keys.remove(&key) {
                self.speculative_guard.record_outcome(true);
            }
            if let Some(entry) = self.ram_slots.get_mut(&key) {
                entry.last_used_tick = now_tick;
                if let Some(cached) = entry.to_cached_gguf() {
                    self.tier2_hits = self.tier2_hits.saturating_add(1);
                    results[idx] = Some(cached);
                    continue;
                }
            }
            if let Some(nvme) = &self.nvme
                && nvme.contains_key(key)
            {
                miss_slots.push((idx, key));
                if !unique_miss_keys.contains(&key) {
                    unique_miss_keys.push(key);
                }
            }
        }

        if !unique_miss_keys.is_empty()
            && let Some(nvme) = &self.nvme
        {
            let loaded = nvme
                .read_misses_direct(&unique_miss_keys, IoPriority::DueParked, false, 0, None)
                .map_err(|e| match e {
                    ReadMissesError::Infer(err) => err,
                    ReadMissesError::ReadAheadBlockedByParked => {
                        InferError::InvalidRequest("unexpected ReadAhead block on DueParked".to_owned())
                    }
                    ReadMissesError::Cancelled => InferError::Cancelled,
                })?;

            let mut loaded_map: HashMap<ExpertKey, CachedGgufExpert> =
                HashMap::with_capacity(loaded.len());
            for item in loaded {
                if self.in_flight_prefetch_keys.contains_key(&item.key) {
                    self.superseded_in_flight_prefetches.insert(item.key);
                }
                self.nvme_bytes_read = self.nvme_bytes_read.saturating_add(item.nvme_bytes_read);
                self.tier3_nvme_reads = self.tier3_nvme_reads.saturating_add(1);
                if let Some(meta) = item.payload.gguf_meta.as_ref() {
                    let cached = CachedGgufExpert {
                        gate_kind: meta.gate_kind,
                        gate_out_dim: meta.gate_out_dim,
                        gate_in_dim: meta.gate_in_dim,
                        gate_bytes: usize::try_from(item.payload.gate_bytes).unwrap_or(0),
                        up_kind: meta.up_kind,
                        up_out_dim: meta.up_out_dim,
                        up_in_dim: meta.up_in_dim,
                        up_bytes: usize::try_from(item.payload.up_bytes).unwrap_or(0),
                        down_kind: meta.down_kind,
                        down_out_dim: meta.down_out_dim,
                        down_in_dim: meta.down_in_dim,
                        down_bytes: usize::try_from(item.payload.down_bytes).unwrap_or(0),
                        gate_bias: meta.gate_bias.clone(),
                        up_bias: meta.up_bias.clone(),
                        down_bias: meta.down_bias.clone(),
                        buffer: Arc::clone(&item.payload.buffer),
                    };
                    loaded_map.insert(item.key, cached);
                }
                self.insert_ram_buffer(item.key, item.payload);
            }
            for (idx, key) in miss_slots {
                if let Some(cached) = loaded_map.get(&key) {
                    results[idx] = Some(cached.clone());
                }
            }
        }

        self.speculative_guard
            .settle_unused_for_layer(layer_idx, expert_ids);
        let _ = self.evaluate_lookahead_guardrail();
        Ok(results)
    }

    /// Resolves Top-K experts across Tier-1 VRAM -> Tier-2 RAM -> Tier-3 NVMe Direct-IO
    /// (`IoPriority::DueParked`), returning pin leases and the 3-way cold dispatch lane.
    pub fn resolve_experts_step(
        &mut self,
        layer_idx: u16,
        expert_ids: &[u16],
        batch_tokens: usize,
        is_prompt_group: bool,
    ) -> Result<TieredResolveStep, InferError> {
        let _ = self.drain_completed_gguf_prefetches();
        self.ram_tick = self.ram_tick.wrapping_add(1);
        let now_tick = self.ram_tick;

        // Classify each expert prior to VRAM promotion so we know exact Tier-1/Tier-2/Tier-3 misses.
        let mut pre_vram_hits = Vec::with_capacity(expert_ids.len());
        let mut pre_ram_hits = Vec::with_capacity(expert_ids.len());
        let mut nvme_misses: Vec<(usize, ExpertKey)> = Vec::new();
        let mut unique_miss_keys: Vec<ExpertKey> = Vec::new();
        let mut unbacked_flags = vec![false; expert_ids.len()];

        for (idx, &eid) in expert_ids.iter().enumerate() {
            let key = ExpertKey {
                layer_idx,
                expert_id: eid,
            };
            let h = self.heat_counts.entry(key).or_insert(0);
            *h = h.saturating_add(1);

            if self.unused_prefetches.remove(&key) {
                self.prefetch_used_count = self
                    .prefetch_used_count
                    .saturating_add(1)
                    .min(self.prefetched_count);
            }

            if self.vram.contains(key) {
                pre_vram_hits.push(true);
                pre_ram_hits.push(false);
            } else if let Some(ram_entry) = self.ram_slots.get_mut(&key) {
                ram_entry.last_used_tick = now_tick;
                pre_vram_hits.push(false);
                pre_ram_hits.push(true);
            } else {
                pre_vram_hits.push(false);
                pre_ram_hits.push(false);
                if let Some(nvme) = &self.nvme
                    && nvme.contains_key(key)
                {
                    nvme_misses.push((idx, key));
                    if !unique_miss_keys.contains(&key) {
                        unique_miss_keys.push(key);
                    }
                } else {
                    unbacked_flags[idx] = true;
                }
            }
        }

        // Batch-read Tier-3 NVMe misses at `IoPriority::DueParked`.
        let mut nvme_loaded: HashMap<usize, u64> = HashMap::new();
        if !unique_miss_keys.is_empty()
            && let Some(nvme) = &self.nvme
        {
            let loaded = nvme
                .read_misses_direct(&unique_miss_keys, IoPriority::DueParked, false, 0, None)
                .map_err(|e| match e {
                    ReadMissesError::Infer(err) => err,
                    ReadMissesError::ReadAheadBlockedByParked => InferError::InvalidRequest(
                        "unexpected ReadAhead block on DueParked".to_owned(),
                    ),
                    ReadMissesError::Cancelled => InferError::Cancelled,
                })?;
            let mut key_bytes: HashMap<ExpertKey, u64> = HashMap::with_capacity(loaded.len());
            for item in loaded {
                if self.in_flight_prefetch_keys.contains_key(&item.key) {
                    self.superseded_in_flight_prefetches.insert(item.key);
                }
                self.nvme_bytes_read = self.nvme_bytes_read.saturating_add(item.nvme_bytes_read);
                key_bytes.insert(item.key, item.nvme_bytes_read);
                self.insert_ram_buffer(item.key, item.payload);
            }
            for (idx, key) in nvme_misses {
                if let Some(&bytes_read) = key_bytes.get(&key) {
                    nvme_loaded.insert(idx, bytes_read);
                }
            }
        }

        // Resolve W-TinyLFU VRAM pin leases (admitting available Tier-2/3 experts into VRAM).
        let (vram_res, pin_handle) = self.vram.resolve_topk_pinned(layer_idx, expert_ids);

        let mut hits = Vec::with_capacity(expert_ids.len());
        let mut tier1_hits = 0usize;
        let mut tier2_hits = 0usize;
        let mut tier3_nvme_reads = 0usize;
        let mut step_nvme_bytes = 0u64;

        for (idx, vr) in vram_res.into_iter().enumerate() {
            let promoted_slot = match vr {
                ExpertResidency::VramHit { slot_idx } | ExpertResidency::Promoted { slot_idx, .. } => {
                    Some(slot_idx)
                }
                ExpertResidency::PinnedZeroCopy => None,
            };
            if pre_vram_hits[idx] {
                tier1_hits += 1;
                self.tier1_hits += 1;
                hits.push(ExpertTierHit::Tier1Vram {
                    slot_idx: promoted_slot.unwrap_or(0),
                });
            } else if pre_ram_hits[idx] {
                tier2_hits += 1;
                self.tier2_hits += 1;
                hits.push(ExpertTierHit::Tier2Ram {
                    promoted_vram_slot: promoted_slot,
                });
            } else if let Some(&bytes_read) = nvme_loaded.get(&idx) {
                tier3_nvme_reads += 1;
                self.tier3_nvme_reads += 1;
                step_nvme_bytes = step_nvme_bytes.saturating_add(bytes_read);
                hits.push(ExpertTierHit::Tier3NvmeDirectIo {
                    bytes_read,
                    promoted_vram_slot: promoted_slot,
                });
            } else {
                let _ = unbacked_flags[idx];
                hits.push(ExpertTierHit::MissUnbacked);
            }
        }

        let vram_miss_count = expert_ids.len().saturating_sub(tier1_hits);
        let all_misses_already_in_ram =
            vram_miss_count > 0 && tier2_hits == vram_miss_count && tier3_nvme_reads == 0;
        let cold_lane = self.route_cold_lane(
            vram_miss_count,
            batch_tokens,
            all_misses_already_in_ram,
            is_prompt_group,
        );

        let _ = self.evaluate_lookahead_guardrail();

        Ok(TieredResolveStep {
            hits,
            pin_handle,
            cold_lane,
            tier1_hits,
            tier2_hits,
            tier3_nvme_reads,
            nvme_bytes_read: step_nvme_bytes,
        })
    }

    pub fn release_step_pins(&mut self, handle: PinnedStepHandle) {
        self.vram.release_step_pins(handle);
    }

    /// Issues layer `L-1` lookahead prefetch reads at `IoPriority::ReadAhead`.
    ///
    /// Respects [`Self::evaluate_lookahead_guardrail`]: when `prefetch_depth == 0` (degraded),
    /// skips all lookahead I/O cleanly. When a `DueParked` request is active on the volume,
    /// `try_read_batch_direct_prioritized` blocks `ReadAhead` without stalling the decode step.
    pub fn prefetch_layer_lookahead(
        &mut self,
        target_layer_idx: u16,
        predicted_expert_ids: &[u16],
    ) -> Result<usize, InferError> {
        if self.read_ahead_paused {
            return Ok(0);
        }
        let depth = self.evaluate_lookahead_guardrail() as usize;
        if depth == 0 || predicted_expert_ids.is_empty() {
            return Ok(0);
        }

        let mut candidates: Vec<ExpertKey> = Vec::new();
        for &eid in predicted_expert_ids {
            if candidates.len() >= depth {
                break;
            }
            let key = ExpertKey {
                layer_idx: target_layer_idx,
                expert_id: eid,
            };
            if self.vram.contains(key) || self.ram_slots.contains_key(&key) {
                continue;
            }
            if let Some(nvme) = &self.nvme
                && nvme.contains_key(key)
                && !candidates.contains(&key)
            {
                candidates.push(key);
            }
        }
        if candidates.is_empty() {
            return Ok(0);
        }

        let Some(nvme) = &self.nvme else {
            return Ok(0);
        };
        match nvme.read_misses_direct(&candidates, IoPriority::ReadAhead, true, 10_000, None) {
            Ok(items) => {
                let mut loaded = 0usize;
                for item in items {
                    self.nvme_bytes_read = self.nvme_bytes_read.saturating_add(item.nvme_bytes_read);
                    self.insert_ram_buffer(item.key, item.payload);
                    self.prefetched_count = self.prefetched_count.saturating_add(1);
                    self.unused_prefetches.insert(item.key);
                    loaded += 1;
                }
                let _ = self.evaluate_lookahead_guardrail();
                Ok(loaded)
            }
            Err(ReadMissesError::ReadAheadBlockedByParked | ReadMissesError::Cancelled) => {
                let _ = self.evaluate_lookahead_guardrail();
                Ok(0)
            }
            Err(ReadMissesError::Infer(err)) => Err(err),
        }
    }

    fn record_layer_hot_experts(&mut self, layer_idx: u16, expert_ids: &[u16]) {
        if expert_ids.is_empty() {
            return;
        }
        let recent = self.layer_recent_experts.entry(layer_idx).or_default();
        for &eid in expert_ids.iter().rev() {
            if let Some(pos) = recent.iter().position(|&x| x == eid) {
                recent.remove(pos);
            }
            recent.insert(0, eid);
        }
        recent.truncate(MAX_RECENT_EXPERTS_PER_LAYER);
    }

    /// Returns the number of GGUF expert keys currently queued or executing in async `ReadAhead` prefetch.
    #[must_use]
    pub fn in_flight_gguf_prefetch_count(&self) -> usize {
        self.in_flight_prefetch_keys.len()
    }

    /// Returns the smallest MoE layer index strictly greater than `layer_idx` from
    /// registered NVMe expert spans or observed layer routing history, supporting
    /// alternating Dense/MoE models where the next MoE layer is not `layer_idx + 1`.
    #[must_use]
    pub fn next_moe_layer_after(&self, layer_idx: usize) -> Option<usize> {
        let cur = u16::try_from(layer_idx).ok()?;
        let from_nvme = self.nvme.as_deref().and_then(|n| n.next_layer_after(cur));
        let from_recent = self
            .layer_recent_experts
            .keys()
            .copied()
            .filter(|&l| l > cur)
            .min();
        match (from_nvme, from_recent) {
            (Some(a), Some(b)) => Some(usize::from(a.min(b))),
            (Some(a), None) | (None, Some(a)) => Some(usize::from(a)),
            (None, None) => None,
        }
    }

    fn collect_prefetch_evictable_slots(&self, target_layer: u16) -> Vec<PrefetchEvictCandidate> {
        let mut evictable: Vec<PrefetchEvictCandidate> = self
            .ram_slots
            .iter()
            .filter_map(|(&key, entry)| {
                if key.layer_idx == target_layer
                    || self.vram.is_key_pinned(key)
                    || self.unused_prefetches.contains(&key)
                    || self.ram_tick.saturating_sub(entry.last_used_tick)
                        <= PREFETCH_RECENT_TICK_GUARD
                {
                    return None;
                }
                Some(PrefetchEvictCandidate {
                    key,
                    bytes: entry.buffer.as_slice().len(),
                    heat: self.heat_counts.get(&key).copied().unwrap_or(0),
                    freq: self.vram.frequency_estimate(key),
                    last_used_tick: entry.last_used_tick,
                })
            })
            .collect();
        evictable.sort_by_key(|v| (v.heat, v.freq, v.last_used_tick));
        evictable
    }

    fn insert_prefetched_ram_buffer(&mut self, key: ExpertKey, payload: RamInsertPayload) -> bool {
        if self.ram_capacity == 0
            || self.ram_byte_budget == Some(0)
            || self.ram_slots.contains_key(&key)
        {
            return false;
        }
        let new_bytes = payload.buffer.as_slice().len();
        if let Some(budget) = self.ram_byte_budget
            && new_bytes > budget
        {
            return false;
        }

        let slots_needed = usize::from(self.ram_slots.len() >= self.ram_capacity);
        let bytes_needed = self.ram_byte_budget.map_or(0, |budget| {
            self.ram_used_bytes()
                .saturating_add(new_bytes)
                .saturating_sub(budget)
        });

        if slots_needed > 0 || bytes_needed > 0 {
            let cand_heat = self.heat_counts.get(&key).copied().unwrap_or(0);
            let evictable = self.collect_prefetch_evictable_slots(key.layer_idx);
            let mut freed_bytes = 0usize;
            let mut victims = Vec::new();
            for slot in evictable {
                if freed_bytes >= bytes_needed && victims.len() >= slots_needed {
                    break;
                }
                if slot.heat > cand_heat {
                    break;
                }
                freed_bytes = freed_bytes.saturating_add(slot.bytes);
                victims.push(slot.key);
            }
            if freed_bytes < bytes_needed || victims.len() < slots_needed {
                return false;
            }
            for victim_key in victims {
                self.ram_slots.remove(&victim_key);
                self.unused_prefetches.remove(&victim_key);
                self.speculative_guard.on_key_evicted(victim_key);
            }
        }

        self.ram_slots.insert(
            key,
            RamExpertEntry {
                last_used_tick: self.ram_tick,
                ggml_type: payload.ggml_type,
                gate_bytes: payload.gate_bytes,
                up_bytes: payload.up_bytes,
                down_bytes: payload.down_bytes,
                buffer: payload.buffer,
                gguf_meta: payload.gguf_meta,
            },
        );
        true
    }

    /// Drains any completed asynchronous GGUF expert buffers into the Tier-2 RAM LRU pool.
    pub fn drain_completed_gguf_prefetches(&mut self) -> usize {
        let Some(prefetcher) = &self.async_prefetcher else {
            return 0;
        };
        let completed = prefetcher.drain_completed();
        self.apply_completed_gguf_prefetches(completed, None)
    }

    fn apply_completed_gguf_prefetches(
        &mut self,
        completed: Vec<prefetcher::PrefetchBatchDone>,
        needed_now: Option<&HashSet<ExpertKey>>,
    ) -> usize {
        if completed.is_empty() {
            return 0;
        }
        let mut inserted = 0usize;
        for batch in completed {
            let batch_layer = batch.keys.first().map(|k| k.layer_idx);
            let mut active_keys: HashSet<ExpertKey> = HashSet::with_capacity(batch.keys.len());
            let mut explicit_spec_keys: HashSet<ExpertKey> = HashSet::new();
            let mut explicit_exact_keys: HashSet<ExpertKey> = HashSet::new();
            for key in &batch.keys {
                if self.in_flight_prefetch_keys.get(key).copied() == Some(batch.epoch) {
                    self.in_flight_prefetch_keys.remove(key);
                    active_keys.insert(*key);
                    if self.in_flight_speculative_keys.remove(key) {
                        explicit_spec_keys.insert(*key);
                    }
                    if self.in_flight_exact_keys.remove(key) {
                        explicit_exact_keys.insert(*key);
                    }
                }
            }
            if active_keys.is_empty() {
                continue;
            }
            match batch.result {
                Ok(items) => {
                    self.consecutive_prefetch_io_errors = 0;
                    for item in items {
                        if !active_keys.contains(&item.key) {
                            continue;
                        }
                        let is_needed = needed_now.is_some_and(|s| s.contains(&item.key));
                        let is_exact = explicit_exact_keys.contains(&item.key);
                        let is_spec = explicit_spec_keys.contains(&item.key);
                        if self.read_ahead_paused && !is_needed && !is_exact {
                            self.superseded_in_flight_prefetches.remove(&item.key);
                            continue;
                        }
                        self.nvme_bytes_read =
                            self.nvme_bytes_read.saturating_add(item.nvme_bytes_read);
                        if is_exact && item.nvme_bytes_read > 0 {
                            self.tier3_nvme_reads = self.tier3_nvme_reads.saturating_add(1);
                        }
                        let superseded = self.superseded_in_flight_prefetches.remove(&item.key);
                        if superseded
                            || self.ram_slots.contains_key(&item.key)
                            || self.vram.contains(item.key)
                        {
                            continue;
                        }
                        if is_needed {
                            self.insert_ram_buffer(item.key, item.payload);
                            self.in_flight_coalesced_hits =
                                self.in_flight_coalesced_hits.saturating_add(1);
                            if is_spec {
                                self.speculative_guard.record_outcome(true);
                            } else if !is_exact {
                                self.prefetched_count = self.prefetched_count.saturating_add(1);
                                self.unused_prefetches.insert(item.key);
                            }
                            inserted += 1;
                            continue;
                        }
                        if self.insert_prefetched_ram_buffer(item.key, item.payload) {
                            if is_spec {
                                self.speculative_guard.pending_keys.insert(item.key);
                            } else if !is_exact {
                                self.prefetched_count = self.prefetched_count.saturating_add(1);
                                self.unused_prefetches.insert(item.key);
                            }
                            inserted += 1;
                        }
                    }
                    for key in &active_keys {
                        self.superseded_in_flight_prefetches.remove(key);
                    }
                }
                Err(ReadMissesError::ReadAheadBlockedByParked) => {
                    for key in &active_keys {
                        self.superseded_in_flight_prefetches.remove(key);
                    }
                    self.prefetch_blocked_skips = self.prefetch_blocked_skips.saturating_add(1);
                }
                Err(ReadMissesError::Cancelled) => {
                    for key in &active_keys {
                        self.superseded_in_flight_prefetches.remove(key);
                    }
                }
                Err(ReadMissesError::Infer(err)) => {
                    for key in &active_keys {
                        self.superseded_in_flight_prefetches.remove(key);
                    }
                    self.prefetch_io_errors = self.prefetch_io_errors.saturating_add(1);
                    self.consecutive_prefetch_io_errors =
                        self.consecutive_prefetch_io_errors.saturating_add(1);
                    tracing::warn!(
                        layer_idx = ?batch_layer,
                        consecutive_errors = self.consecutive_prefetch_io_errors,
                        total_errors = self.prefetch_io_errors,
                        error = %err,
                        "async GGUF expert ReadAhead prefetch failed"
                    );
                    if self.consecutive_prefetch_io_errors >= MAX_CONSECUTIVE_PREFETCH_IO_ERRORS {
                        self.prefetch_depth = 0;
                        self.lookahead_degraded = true;
                        self.degradation_reason = Some(format!(
                            "consecutive_prefetch_io_errors {} >= {} (last: {err})",
                            self.consecutive_prefetch_io_errors,
                            MAX_CONSECUTIVE_PREFETCH_IO_ERRORS
                        ));
                    }
                }
            }
        }
        inserted
    }

    /// Submits explicit expert candidates from the GPU router / miss path into the background
    /// `AsyncGgufPrefetcher`.
    ///
    /// - Filters out experts already resident in VRAM/RAM or already in-flight.
    /// - `is_speculative == false` (same-layer exact miss) takes strict queue priority over
    ///   `is_speculative == true` (cross-layer lookahead).
    /// - `is_speculative == true` is protected by the sliding-window backoff guardrail (N=64)
    ///   with automatic cooldown probe recovery instead of permanent latch shutdown.
    pub fn prefetch_explicit_experts(
        &mut self,
        layer_idx: usize,
        expert_ids: &[u32],
        is_speculative: bool,
    ) -> bool {
        if expert_ids.is_empty()
            || self.ram_capacity == 0
            || self.ram_byte_budget == Some(0)
            || self.consecutive_prefetch_io_errors >= MAX_CONSECUTIVE_PREFETCH_IO_ERRORS
        {
            return false;
        }
        if is_speculative && self.read_ahead_paused {
            return false;
        }
        let _ = self.drain_completed_gguf_prefetches();
        if is_speculative
            && (self.read_ahead_paused || !self.speculative_guard.allow_submission())
        {
            return false;
        }
        let Ok(layer_u16) = u16::try_from(layer_idx) else {
            return false;
        };
        let Some(nvme) = self.nvme.as_ref().map(Arc::clone) else {
            return false;
        };

        let (in_flight_bytes, completed_bytes) = self
            .async_prefetcher
            .as_ref()
            .map_or((0, 0), AsyncGgufPrefetcher::pending_bytes);
        let occupied_bytes = self
            .ram_used_bytes()
            .saturating_add(in_flight_bytes)
            .saturating_add(completed_bytes);
        let mut remaining_free_bytes = self
            .ram_byte_budget
            .map(|budget| budget.saturating_sub(occupied_bytes));
        let mut free_slots = self.ram_capacity.saturating_sub(
            self.ram_slots
                .len()
                .saturating_add(self.in_flight_prefetch_keys.len()),
        );
        let evictable = if is_speculative {
            self.collect_prefetch_evictable_slots(layer_u16)
        } else {
            Vec::new()
        };
        let mut evict_cursor = 0usize;
        let mut total_candidate_bytes = 0usize;
        let mut candidates = Vec::with_capacity(expert_ids.len());

        for &eid_u32 in expert_ids {
            let Ok(eid) = u16::try_from(eid_u32) else {
                continue;
            };
            let key = ExpertKey {
                layer_idx: layer_u16,
                expert_id: eid,
            };
            if self.vram.contains(key)
                || self.ram_slots.contains_key(&key)
                || self.in_flight_prefetch_keys.contains_key(&key)
                || candidates.contains(&key)
                || !nvme.contains_key(key)
            {
                continue;
            }
            let exp_bytes = nvme.gguf_expert_payload_bytes(key).unwrap_or(0);
            if let Some(budget) = self.ram_byte_budget
                && exp_bytes > budget
            {
                continue;
            }
            if is_speculative {
                let cand_heat = self.heat_counts.get(&key).copied().unwrap_or(0);
                let bytes_needed =
                    remaining_free_bytes.map_or(0, |free| exp_bytes.saturating_sub(free));
                let slots_needed = usize::from(free_slots == 0);
                if bytes_needed > 0 || slots_needed > 0 {
                    let mut probe = evict_cursor;
                    let mut freed_bytes = 0usize;
                    let mut freed_slots = 0usize;
                    while (freed_bytes < bytes_needed || freed_slots < slots_needed)
                        && probe < evictable.len()
                    {
                        if evictable[probe].heat > cand_heat {
                            break;
                        }
                        freed_bytes = freed_bytes.saturating_add(evictable[probe].bytes);
                        freed_slots = freed_slots.saturating_add(1);
                        probe += 1;
                    }
                    if freed_bytes < bytes_needed || freed_slots < slots_needed {
                        continue;
                    }
                    evict_cursor = probe;
                    if let Some(free) = &mut remaining_free_bytes {
                        *free = free.saturating_add(freed_bytes).saturating_sub(exp_bytes);
                    }
                    free_slots = free_slots.saturating_add(freed_slots).saturating_sub(1);
                } else {
                    if let Some(free) = &mut remaining_free_bytes {
                        *free = free.saturating_sub(exp_bytes);
                    }
                    free_slots = free_slots.saturating_sub(1);
                }
            }
            total_candidate_bytes = total_candidate_bytes.saturating_add(exp_bytes);
            candidates.push(key);
        }
        if candidates.is_empty() {
            return false;
        }
        if self.async_prefetcher.is_none() {
            self.async_prefetcher = AsyncGgufPrefetcher::spawn();
        }
        let Some(prefetcher) = &self.async_prefetcher else {
            return false;
        };
        let epoch = self.next_prefetch_epoch;
        if prefetcher.try_submit_with_priority(
            nvme,
            candidates.clone(),
            total_candidate_bytes,
            epoch,
            is_speculative,
        ) {
            self.next_prefetch_epoch = self.next_prefetch_epoch.wrapping_add(1).max(1);
            for key in candidates {
                self.in_flight_prefetch_keys.insert(key, epoch);
                if is_speculative {
                    self.in_flight_speculative_keys.insert(key);
                } else {
                    self.in_flight_exact_keys.insert(key);
                }
            }
            true
        } else {
            false
        }
    }

    /// Submits non-blocking `IoPriority::ReadAhead` async reads into `AsyncStorageEngine` for
    /// `next_layer_idx`'s recently-used hot experts that are not yet resident in RAM LRU.
    ///
    /// Bounded to `prefetch_depth.min(MAX_GGUF_HOT_PREFETCH_EXPERTS)` experts per call,
    /// tracks remaining RAM budget after resident + in-flight + completed bytes, and strictly
    /// yields to `IoPriority::DueParked` traffic without thrashing recently-hit or hot slots.
    pub fn prefetch_gguf_layer_hot_experts(&mut self, next_layer_idx: usize) -> usize {
        if self.read_ahead_paused {
            return 0;
        }
        let _ = self.drain_completed_gguf_prefetches();
        if self.read_ahead_paused
            || self.lookahead_degraded
            || self.prefetch_depth == 0
            || self.ram_capacity == 0
            || self.ram_byte_budget == Some(0)
        {
            return 0;
        }
        let Ok(layer_u16) = u16::try_from(next_layer_idx) else {
            return 0;
        };
        let Some(nvme) = self.nvme.as_ref().map(Arc::clone) else {
            return 0;
        };
        let Some(recent) = self.layer_recent_experts.get(&layer_u16) else {
            return 0;
        };
        if recent.is_empty() {
            return 0;
        }

        let depth_limit = usize::try_from(self.prefetch_depth)
            .unwrap_or(MAX_GGUF_HOT_PREFETCH_EXPERTS)
            .min(MAX_GGUF_HOT_PREFETCH_EXPERTS);
        let max_candidates = depth_limit.min(self.ram_capacity);
        if max_candidates == 0 {
            return 0;
        }

        let (in_flight_bytes, completed_bytes) = self
            .async_prefetcher
            .as_ref()
            .map_or((0, 0), AsyncGgufPrefetcher::pending_bytes);
        let occupied_bytes = self
            .ram_used_bytes()
            .saturating_add(in_flight_bytes)
            .saturating_add(completed_bytes);
        let mut remaining_free_bytes = self
            .ram_byte_budget
            .map(|budget| budget.saturating_sub(occupied_bytes));
        let mut free_slots = self.ram_capacity.saturating_sub(
            self.ram_slots
                .len()
                .saturating_add(self.in_flight_prefetch_keys.len()),
        );
        let evictable = self.collect_prefetch_evictable_slots(layer_u16);
        let mut evict_cursor = 0usize;
        let mut total_candidate_bytes = 0usize;
        let mut candidates = Vec::with_capacity(max_candidates);

        for &eid in recent {
            if candidates.len() >= max_candidates {
                break;
            }
            let key = ExpertKey {
                layer_idx: layer_u16,
                expert_id: eid,
            };
            if self.vram.contains(key)
                || self.ram_slots.contains_key(&key)
                || self.in_flight_prefetch_keys.contains_key(&key)
                || candidates.contains(&key)
                || !nvme.contains_key(key)
            {
                continue;
            }
            let exp_bytes = nvme.gguf_expert_payload_bytes(key).unwrap_or(0);
            if let Some(budget) = self.ram_byte_budget
                && exp_bytes > budget
            {
                continue;
            }

            let cand_heat = self.heat_counts.get(&key).copied().unwrap_or(0);
            let bytes_needed = remaining_free_bytes
                .map_or(0, |free| exp_bytes.saturating_sub(free));
            let slots_needed = usize::from(free_slots == 0);

            if bytes_needed > 0 || slots_needed > 0 {
                let mut probe = evict_cursor;
                let mut freed_bytes = 0usize;
                let mut freed_slots = 0usize;
                while (freed_bytes < bytes_needed || freed_slots < slots_needed)
                    && probe < evictable.len()
                {
                    if evictable[probe].heat > cand_heat {
                        break;
                    }
                    freed_bytes = freed_bytes.saturating_add(evictable[probe].bytes);
                    freed_slots = freed_slots.saturating_add(1);
                    probe += 1;
                }
                if freed_bytes < bytes_needed || freed_slots < slots_needed {
                    break;
                }
                evict_cursor = probe;
                if let Some(free) = &mut remaining_free_bytes {
                    *free = free.saturating_add(freed_bytes).saturating_sub(exp_bytes);
                }
                free_slots = free_slots.saturating_add(freed_slots).saturating_sub(1);
            } else {
                if let Some(free) = &mut remaining_free_bytes {
                    *free = free.saturating_sub(exp_bytes);
                }
                free_slots = free_slots.saturating_sub(1);
            }

            total_candidate_bytes = total_candidate_bytes.saturating_add(exp_bytes);
            candidates.push(key);
        }
        if candidates.is_empty() {
            return 0;
        }

        if self.async_prefetcher.is_none() {
            self.async_prefetcher = AsyncGgufPrefetcher::spawn();
        }
        let Some(prefetcher) = &self.async_prefetcher else {
            return 0;
        };
        let count = candidates.len();
        let epoch = self.next_prefetch_epoch;
        if prefetcher.try_submit_with_epoch(nvme, candidates.clone(), total_candidate_bytes, epoch) {
            self.next_prefetch_epoch = self.next_prefetch_epoch.wrapping_add(1).max(1);
            for key in candidates {
                self.in_flight_prefetch_keys.insert(key, epoch);
            }
            count
        } else {
            0
        }
    }

    /// Evaluates the Adaptive Lookahead Degradation Guardrail against live storage telemetry
    /// and prefetch hit ratio, throttling `prefetch_depth` down to `0` when triggered.
    pub fn evaluate_lookahead_guardrail(&mut self) -> u32 {
        let stats = self
            .nvme
            .as_deref()
            .map(NvmeExpertBacking::storage_stats)
            .unwrap_or_default();
        self.evaluate_lookahead_with_storage_stats(stats)
    }

    /// Evaluates the Adaptive Lookahead Degradation Guardrail using an explicit [`StorageIoStats`] snapshot.
    pub fn evaluate_lookahead_with_storage_stats(&mut self, stats: StorageIoStats) -> u32 {
        if self.lookahead_degraded {
            self.prefetch_depth = 0;
            return 0;
        }
        let ratio = self.invalid_prefetch_ratio();
        if self.prefetched_count >= self.lookahead_cfg.min_prefetch_samples
            && ratio > self.lookahead_cfg.max_invalid_prefetch_ratio
        {
            self.prefetch_depth = 0;
            self.lookahead_degraded = true;
            self.degradation_reason = Some(format!(
                "invalid_prefetch_ratio {:.3} > {:.3} ({}/{} unused)",
                ratio,
                self.lookahead_cfg.max_invalid_prefetch_ratio,
                self.prefetched_count.saturating_sub(self.prefetch_used_count),
                self.prefetched_count
            ));
            return 0;
        }
        if stats.behind_read_ahead_ns > self.lookahead_cfg.max_behind_read_ahead_ns {
            self.prefetch_depth = 0;
            self.lookahead_degraded = true;
            self.degradation_reason = Some(format!(
                "behind_read_ahead_ns {} > {}",
                stats.behind_read_ahead_ns, self.lookahead_cfg.max_behind_read_ahead_ns
            ));
            return 0;
        }
        if stats.read_ahead_blocked_count > self.lookahead_cfg.max_read_ahead_blocked_count {
            self.prefetch_depth = 0;
            self.lookahead_degraded = true;
            self.degradation_reason = Some(format!(
                "read_ahead_blocked_count {} > {}",
                stats.read_ahead_blocked_count, self.lookahead_cfg.max_read_ahead_blocked_count
            ));
            return 0;
        }
        self.prefetch_depth
    }

    /// Exports accumulated `(layer_idx, expert_id, hit_count)` telemetry into `expert_heat.bin`.
    pub fn write_heat_profile(&self, path: &Path) -> Result<usize, InferError> {
        let mut records: Vec<ExpertHeatRecord> = self
            .heat_counts
            .iter()
            .map(|(&k, &cnt)| ExpertHeatRecord {
                layer_idx: k.layer_idx,
                expert_id: k.expert_id,
                hit_count: cnt,
            })
            .collect();
        records.sort_by(|a, b| {
            b.hit_count
                .cmp(&a.hit_count)
                .then_with(|| a.layer_idx.cmp(&b.layer_idx))
                .then_with(|| a.expert_id.cmp(&b.expert_id))
        });
        write_expert_heat_file(path, &records)?;
        Ok(records.len())
    }

    /// Reads `expert_heat.bin` records for inspection or layout optimization.
    pub fn read_heat_profile(path: &Path) -> Result<Vec<ExpertHeatRecord>, InferError> {
        read_expert_heat_file(path)
    }

    #[must_use]
    pub fn snapshot_stats(&self) -> TieredPoolStats {
        TieredPoolStats {
            vram_resident: self.vram.resident_count(),
            vram_capacity: self.vram.capacity(),
            ram_resident: self.ram_slots.len(),
            ram_capacity: self.ram_capacity,
            tier1_hits: self.tier1_hits,
            tier2_hits: self.tier2_hits,
            tier3_nvme_reads: self.tier3_nvme_reads,
            nvme_bytes_read: self.nvme_bytes_read,
            prefetched_count: self.prefetched_count,
            prefetch_used_count: self.prefetch_used_count,
            invalid_prefetch_ratio: self.invalid_prefetch_ratio(),
            prefetch_depth: self.prefetch_depth,
            lookahead_degraded: self.lookahead_degraded,
            storage_stats: self.nvme.as_deref().map(NvmeExpertBacking::storage_stats),
        }
    }
}

struct PrefetchEvictCandidate {
    key: ExpertKey,
    bytes: usize,
    heat: u64,
    freq: u8,
    last_used_tick: u64,
}

struct RamInsertPayload {
    ggml_type: u32,
    gate_bytes: u64,
    up_bytes: u64,
    down_bytes: u64,
    buffer: Arc<AlignedIoBuffer>,
    gguf_meta: Option<RamGgufMeta>,
}

#[cfg(test)]
mod tests {
    use prism_hal::{AsyncStorageEngine, StorageIoStats};

    use crate::loader::prism_pack::{
        PrismV3ExpertBlobInput, optimize_prism_v3_layout, write_prism_v3_with_experts,
    };

    use super::*;

    #[test]
    fn three_way_cold_expert_router_splits_host_stage_cpu_simd_and_ce_dma() {
        // 1. Tiny RAM miss (miss_count <= 2 && batch_tokens <= 2 && expert_in_ram) -> HostStageZeroCopy
        assert_eq!(
            select_cold_expert_dispatch_lane(ColdExpertRouteQuery {
                miss_count: 1,
                batch_tokens: 1,
                expert_in_ram: true,
                is_prompt_group: false,
                has_host_ram_cpu_winner: true,
                is_unified_memory: false,
            }),
            ColdExpertDispatchLane::HostStageZeroCopy
        );
        assert_eq!(
            select_cold_expert_dispatch_lane(ColdExpertRouteQuery {
                miss_count: 2,
                batch_tokens: 2,
                expert_in_ram: true,
                is_prompt_group: false,
                has_host_ram_cpu_winner: true,
                is_unified_memory: false,
            }),
            ColdExpertDispatchLane::HostStageZeroCopy
        );

        // 2. Low-M / short decode (batch_tokens <= 4) when not eligible for HostStageZeroCopy -> CpuSimdNumaInPlace
        assert_eq!(
            select_cold_expert_dispatch_lane(ColdExpertRouteQuery {
                miss_count: 4,
                batch_tokens: 2,
                expert_in_ram: true,
                is_prompt_group: false,
                has_host_ram_cpu_winner: true,
                is_unified_memory: false,
            }),
            ColdExpertDispatchLane::CpuSimdNumaInPlace
        );
        assert_eq!(
            select_cold_expert_dispatch_lane(ColdExpertRouteQuery {
                miss_count: 1,
                batch_tokens: 4,
                expert_in_ram: false,
                is_prompt_group: false,
                has_host_ram_cpu_winner: true,
                is_unified_memory: false,
            }),
            ColdExpertDispatchLane::CpuSimdNumaInPlace
        );

        // 3. Long Prefill / high-M batch (batch_tokens >= 8 or Prompt Group) -> CeDmaLayerMajorBatch
        assert_eq!(
            select_cold_expert_dispatch_lane(ColdExpertRouteQuery {
                miss_count: 1,
                batch_tokens: 8,
                expert_in_ram: true,
                is_prompt_group: false,
                has_host_ram_cpu_winner: true,
                is_unified_memory: false,
            }),
            ColdExpertDispatchLane::CeDmaLayerMajorBatch
        );
        assert_eq!(
            select_cold_expert_dispatch_lane(ColdExpertRouteQuery {
                miss_count: 1,
                batch_tokens: 2,
                expert_in_ram: true,
                is_prompt_group: true,
                has_host_ram_cpu_winner: true,
                is_unified_memory: false,
            }),
            ColdExpertDispatchLane::CeDmaLayerMajorBatch
        );
    }

    #[test]
    fn tiered_pool_unifies_vram_ram_nvme_and_degrades_lookahead_above_35_pct_invalid_ratio()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let prism_path = tmp.path().join("tiered_experts.prism");

        let mut blobs = Vec::new();
        for eid in 0..8u16 {
            let g = vec![(eid as u8).wrapping_add(1); 128];
            let u = vec![(eid as u8).wrapping_add(17); 128];
            let d = vec![(eid as u8).wrapping_add(33); 128];
            blobs.push((eid, g, u, d));
        }
        let inputs: Vec<PrismV3ExpertBlobInput<'_>> = blobs
            .iter()
            .map(|(eid, g, u, d)| PrismV3ExpertBlobInput {
                layer_idx: 0,
                expert_id: *eid,
                ggml_type: 12,
                gate_bytes: g,
                up_bytes: u,
                down_bytes: d,
                heat_rank: u32::from(*eid),
            })
            .collect();
        write_prism_v3_with_experts(&prism_path, &[], &inputs, &[])?;

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_prism_v3(&prism_path, Arc::clone(&engine))?;
        let mut pool = TieredExpertPool::with_nvme(2, 4, 16_384, backing);
        assert_eq!(pool.prefetch_depth(), 2);

        // Step 1: experts 0, 1 miss VRAM+RAM -> Tier-3 NVMe Direct-IO (DueParked) -> admitted to VRAM & RAM
        let s1 = pool.resolve_experts_step(0, &[0, 1], 1, false)?;
        assert_eq!(s1.tier3_nvme_reads, 2);
        assert!(s1.nvme_bytes_read >= 2 * 16_384);
        pool.release_step_pins(s1.pin_handle);

        // Step 2: repeat experts 0, 1 -> Tier-1 VRAM hits!
        let s2 = pool.resolve_experts_step(0, &[0, 1], 1, false)?;
        assert_eq!(s2.tier1_hits, 2);
        assert_eq!(s2.tier3_nvme_reads, 0);
        pool.release_step_pins(s2.pin_handle);

        // Pre-populate expert 2 in RAM (evict VRAM slot by touching 3 first or testing RAM miss lane)
        pool.insert_ram_expert(
            ExpertKey {
                layer_idx: 0,
                expert_id: 2,
            },
            12,
            &blobs[2].1,
            &blobs[2].2,
            &blobs[2].3,
        )?;
        let s3 = pool.resolve_experts_step(0, &[2], 1, false)?;
        assert_eq!(s3.tier2_hits, 1);
        assert_eq!(s3.cold_lane, ColdExpertDispatchLane::HostStageZeroCopy);
        pool.release_step_pins(s3.pin_handle);

        // Lookahead prefetch unused experts (4, 5) then (6, 7) -> 4 unused prefetches out of 4 = 100% > 35%!
        let p1 = pool.prefetch_layer_lookahead(0, &[4, 5])?;
        assert_eq!(p1, 2);
        let p2 = pool.prefetch_layer_lookahead(0, &[6, 7])?;
        assert_eq!(p2, 2);
        assert_eq!(pool.prefetched_count(), 4);
        assert_eq!(pool.prefetch_used_count(), 0);
        assert!(pool.invalid_prefetch_ratio() > 0.35);
        assert!(pool.is_lookahead_degraded());
        assert_eq!(pool.prefetch_depth(), 0);

        // Once degraded to 0, subsequent lookahead prefetch does ZERO I/O.
        let p3 = pool.prefetch_layer_lookahead(0, &[3])?;
        assert_eq!(p3, 0);

        // Export heat profile & run layout optimization cleanly
        let heat_path = tmp.path().join("expert_heat.bin");
        let written = pool.write_heat_profile(&heat_path)?;
        assert!(written >= 3);
        let read_back = TieredExpertPool::read_heat_profile(&heat_path)?;
        assert_eq!(read_back.len(), written);

        let opt_path = tmp.path().join("optimized_from_pool.prism");
        let opt_report = optimize_prism_v3_layout(&prism_path, &heat_path, &opt_path)?;
        assert_eq!(opt_report.experts_reordered, 8);

        // Also test behind_read_ahead_ns guardrail trigger on a fresh pool
        let backing2 = NvmeExpertBacking::open_prism_v3(&prism_path, engine)?;
        let mut pool2 = TieredExpertPool::with_nvme(2, 4, 16_384, backing2);
        assert_eq!(pool2.prefetch_depth(), 2);
        let degraded = pool2.evaluate_lookahead_with_storage_stats(StorageIoStats {
            behind_read_ahead_ns: 5_000_000,
            ..StorageIoStats::default()
        });
        assert_eq!(degraded, 0);
        assert!(pool2.is_lookahead_degraded());
        Ok(())
    }

    #[test]
    fn tiered_pool_pressure_shrink_evicts_cold_ram_then_vram_and_restores_backfill()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut pool = TieredExpertPool::new(2, 4, PRISM_STORAGE_ALIGN_BYTES as u64);
        let payload = vec![7u8; 64];
        for eid in 0..4u16 {
            pool.insert_ram_expert(
                ExpertKey {
                    layer_idx: 0,
                    expert_id: eid,
                },
                12,
                &payload,
                &payload,
                &payload,
            )?;
        }
        // Promote experts 0 and 1 into VRAM and heat them up
        let s1 = pool.resolve_experts_step(0, &[0, 1], 1, false)?;
        pool.release_step_pins(s1.pin_handle);
        let s2 = pool.resolve_experts_step(0, &[0, 1], 1, false)?;
        pool.release_step_pins(s2.pin_handle);

        assert_eq!(pool.vram_pool().resident_count(), 2);
        assert_eq!(pool.ram_resident_count(), 4);
        let unit = PRISM_STORAGE_ALIGN_BYTES;
        assert_eq!(pool.total_used_bytes(), 6 * unit);

        // Apply 0.50 pressure on 6-slot full budget -> target 3 slots (2 VRAM + 1 RAM)
        let freed = pool.apply_memory_pressure_ratio(0.50);
        assert_eq!(freed, 3 * unit);
        assert_eq!(pool.total_used_bytes(), 3 * unit);
        assert_eq!(pool.vram_pool().resident_count(), 2);
        assert_eq!(pool.ram_resident_count(), 1);

        // Shrink further to 1 slot -> evicts last RAM slot and 1 VRAM slot
        let freed2 = pool.shrink_to_budget_bytes(unit);
        assert_eq!(freed2, 2 * unit);
        assert_eq!(pool.total_used_bytes(), unit);
        assert_eq!(pool.vram_pool().resident_count(), 1);
        assert_eq!(pool.ram_resident_count(), 0);

        // Restore full budget -> capacity recovers to 2 VRAM + 4 RAM for smooth refill
        let restored = pool.restore_budget_bytes(6 * unit);
        assert_eq!(restored, 6 * unit);
        assert_eq!(pool.vram_pool().capacity(), 2);
        assert_eq!(pool.ram_capacity(), 4);

        pool.insert_ram_expert(
            ExpertKey {
                layer_idx: 0,
                expert_id: 9,
            },
            12,
            &payload,
            &payload,
            &payload,
        )?;
        assert_eq!(pool.ram_resident_count(), 1);
        Ok(())
    }

    #[test]
    fn gguf_shards_direct_io_sector_aligned_paging_and_lru_eviction()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let shard0 = tmp.path().join("model-00001-of-00002.gguf");
        let shard1 = tmp.path().join("model-00002-of-00002.gguf");

        // Shard 0: 40KB; place expert 0 gate at offset = 32, expert 1 gate at offset = 16384 + 96,
        // and expert 2 gate spanning the 32KB sector boundary (32768 - 32).
        let mut s0_bytes: Vec<u8> = (0..(40 * 1024))
            .map(|i| ((i * 13 + 7) % 251) as u8)
            .collect();
        let e0_gate: Vec<u8> = (0..128).map(|i| 0x10_u8.wrapping_add(i as u8)).collect();
        let e1_gate: Vec<u8> = (0..192).map(|i| 0x40_u8.wrapping_add(i as u8)).collect();
        let e2_gate: Vec<u8> = (0..160).map(|i| 0x80_u8.wrapping_add(i as u8)).collect();
        s0_bytes[32..32 + 128].copy_from_slice(&e0_gate);
        s0_bytes[16_384 + 96..16_384 + 96 + 192].copy_from_slice(&e1_gate);
        s0_bytes[32_768 - 32..32_768 - 32 + 160].copy_from_slice(&e2_gate);
        std::fs::write(&shard0, &s0_bytes)?;

        // Shard 1: non-16KB-aligned file length (`16384 + 96 + 224` bytes) to test EOF tail handling!
        let e0_up: Vec<u8> = (0..128).map(|i| 0x20_u8.wrapping_add(i as u8)).collect();
        let e0_down: Vec<u8> = (0..96).map(|i| 0x30_u8.wrapping_add(i as u8)).collect();
        let e1_up: Vec<u8> = (0..192).map(|i| 0x50_u8.wrapping_add(i as u8)).collect();
        let e1_down: Vec<u8> = (0..128).map(|i| 0x60_u8.wrapping_add(i as u8)).collect();
        let e2_up: Vec<u8> = (0..160).map(|i| 0x90_u8.wrapping_add(i as u8)).collect();
        // e2_down sits at the exact EOF tail of shard 1 (`offset = 16384 + 96`, `len = 224`)
        let e2_down: Vec<u8> = (0..224).map(|i| 0xA0_u8.wrapping_add(i as u8)).collect();
        let e2_down_off = 16_384_u64 + 96;
        let shard1_len = (e2_down_off as usize) + e2_down.len();
        let mut s1_bytes: Vec<u8> = (0..shard1_len)
            .map(|i| ((i * 29 + 3) % 241) as u8)
            .collect();
        s1_bytes[32..32 + 128].copy_from_slice(&e0_up);
        s1_bytes[256..256 + 96].copy_from_slice(&e0_down);
        s1_bytes[512..512 + 192].copy_from_slice(&e1_up);
        s1_bytes[1024..1024 + 128].copy_from_slice(&e1_down);
        s1_bytes[2048..2048 + 160].copy_from_slice(&e2_up);
        s1_bytes[e2_down_off as usize..shard1_len].copy_from_slice(&e2_down);
        std::fs::write(&shard1, &s1_bytes)?;

        let mut entries = HashMap::new();
        entries.insert(
            ExpertKey {
                layer_idx: 0,
                expert_id: 0,
            },
            GgufExpertDiskEntry {
                gate: GgufTensorDiskSpan {
                    shard_path: shard0.clone(),
                    file_offset: 32,
                    byte_len: e0_gate.len(),
                    quant_kind: GgmlQuantKind::Q4K,
                    out_dim: 4,
                    in_dim: 32,
                },
                up: Some(GgufTensorDiskSpan {
                    shard_path: shard1.clone(),
                    file_offset: 32,
                    byte_len: e0_up.len(),
                    quant_kind: GgmlQuantKind::Q4K,
                    out_dim: 4,
                    in_dim: 32,
                }),
                down: GgufTensorDiskSpan {
                    shard_path: shard1.clone(),
                    file_offset: 256,
                    byte_len: e0_down.len(),
                    quant_kind: GgmlQuantKind::Q6K,
                    out_dim: 32,
                    in_dim: 4,
                },
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );
        entries.insert(
            ExpertKey {
                layer_idx: 0,
                expert_id: 1,
            },
            GgufExpertDiskEntry {
                gate: GgufTensorDiskSpan {
                    shard_path: shard0.clone(),
                    file_offset: 16_384 + 96,
                    byte_len: e1_gate.len(),
                    quant_kind: GgmlQuantKind::Q4K,
                    out_dim: 4,
                    in_dim: 32,
                },
                up: Some(GgufTensorDiskSpan {
                    shard_path: shard1.clone(),
                    file_offset: 512,
                    byte_len: e1_up.len(),
                    quant_kind: GgmlQuantKind::Q4K,
                    out_dim: 4,
                    in_dim: 32,
                }),
                down: GgufTensorDiskSpan {
                    shard_path: shard1.clone(),
                    file_offset: 1024,
                    byte_len: e1_down.len(),
                    quant_kind: GgmlQuantKind::Q6K,
                    out_dim: 32,
                    in_dim: 4,
                },
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );
        entries.insert(
            ExpertKey {
                layer_idx: 1,
                expert_id: 2,
            },
            GgufExpertDiskEntry {
                gate: GgufTensorDiskSpan {
                    shard_path: shard0,
                    file_offset: 32_768 - 32,
                    byte_len: e2_gate.len(),
                    quant_kind: GgmlQuantKind::Mxfp4,
                    out_dim: 4,
                    in_dim: 32,
                },
                up: Some(GgufTensorDiskSpan {
                    shard_path: shard1.clone(),
                    file_offset: 2048,
                    byte_len: e2_up.len(),
                    quant_kind: GgmlQuantKind::Mxfp4,
                    out_dim: 4,
                    in_dim: 32,
                }),
                down: GgufTensorDiskSpan {
                    shard_path: shard1,
                    file_offset: e2_down_off,
                    byte_len: e2_down.len(),
                    quant_kind: GgmlQuantKind::Mxfp4,
                    out_dim: 32,
                    in_dim: 4,
                },
                gate_bias: Some(vec![1.0, 2.0, 3.0, 4.0]),
                up_bias: None,
                down_bias: None,
            },
        );

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, Arc::clone(&engine))?;
        assert_eq!(backing.shard_file_count(), 2);
        assert!(backing.is_gguf_shards());

        // Budget = 900 bytes: fits experts (0,0) [352B] + (0,1) [512B] = 864B, forcing LRU eviction on (1,2) [544B]
        let mut pool = TieredExpertPool::with_nvme_byte_budget(0, 900, 0, backing);

        // 1. Cold Direct-IO reads for (0,0) and (0,1)
        let res1 = pool.resolve_gguf_experts_step(0, &[0, 1])?;
        let c0 = res1[0].as_ref().ok_or("missing cached (0,0)")?;
        let c1 = res1[1].as_ref().ok_or("missing cached (0,1)")?;
        assert_eq!(c0.gate_slice(), e0_gate.as_slice());
        assert_eq!(c0.up_slice(), e0_up.as_slice());
        assert_eq!(c0.down_slice(), e0_down.as_slice());
        assert_eq!(c1.gate_slice(), e1_gate.as_slice());
        assert_eq!(c1.up_slice(), e1_up.as_slice());
        assert_eq!(c1.down_slice(), e1_down.as_slice());
        assert!(pool.ram_used_bytes() <= 900);
        let stats_after_cold = pool.snapshot_stats();
        assert_eq!(stats_after_cold.tier3_nvme_reads, 2);
        assert!(stats_after_cold.nvme_bytes_read > 0);
        assert!(
            stats_after_cold
                .storage_stats
                .ok_or("missing storage_stats")?
                .physical_bytes_read
                > 0
        );

        // 2. Cache hit on (0,0) refreshes its LRU tick ahead of (0,1) with ZERO new Direct-IO reads!
        let reads_before_hit = pool.snapshot_stats().tier3_nvme_reads;
        let phys_before_hit = engine.stats().physical_bytes_read;
        let res_hit = pool.resolve_gguf_experts_step(0, &[0])?;
        assert_eq!(
            res_hit[0].as_ref().ok_or("missing hit (0,0)")?.gate_slice(),
            e0_gate.as_slice()
        );
        assert_eq!(pool.snapshot_stats().tier3_nvme_reads, reads_before_hit);
        assert_eq!(pool.snapshot_stats().tier2_hits, 1);
        assert_eq!(engine.stats().physical_bytes_read, phys_before_hit);

        // 3. Cold Direct-IO read for (1,2) including sector-spanning gate & EOF tail down:
        //    864 + 544 = 1408 > 900 -> evicts LRU (0,1) [512B], leaving (0,0) [352B] + (1,2) [544B] = 896B <= 900B!
        let res2 = pool.resolve_gguf_experts_step(1, &[2])?;
        let c2 = res2[0].as_ref().ok_or("missing cached (1,2)")?;
        assert_eq!(c2.gate_slice(), e2_gate.as_slice());
        assert_eq!(c2.up_slice(), e2_up.as_slice());
        assert_eq!(c2.down_slice(), e2_down.as_slice());
        assert_eq!(c2.gate_bias.as_deref(), Some([1.0, 2.0, 3.0, 4.0].as_slice()));
        assert!(pool.ram_used_bytes() <= 900);
        assert!(pool.ram_contains(ExpertKey { layer_idx: 0, expert_id: 0 }));
        assert!(!pool.ram_contains(ExpertKey { layer_idx: 0, expert_id: 1 }));
        assert!(pool.ram_contains(ExpertKey { layer_idx: 1, expert_id: 2 }));

        // 4. Verify ReadAhead prefetch on evicted (0,1)
        let pref = pool.prefetch_layer_lookahead(0, &[1])?;
        assert_eq!(pref, 1);
        assert!(pool.ram_used_bytes() <= 900);
        assert!(pool.ram_contains(ExpertKey { layer_idx: 0, expert_id: 1 }));
        Ok(())
    }

    #[test]
    fn gguf_hot_expert_async_prefetch_populates_ram_lru_and_hits_without_disk_read()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let shard = tmp.path().join("prefetch_hot.gguf");
        let e0_gate = vec![11u8; 128];
        let e0_up = vec![12u8; 128];
        let e0_down = vec![13u8; 96]; // 352B
        let e1_gate = vec![21u8; 160];
        let e1_up = vec![22u8; 160];
        let e1_down = vec![23u8; 192]; // 512B
        let e2_gate = vec![31u8; 192];
        let e2_up = vec![32u8; 192];
        let e2_down = vec![33u8; 160]; // 544B

        let mut blob = Vec::new();
        let off = |buf: &mut Vec<u8>, data: &[u8]| -> u64 {
            let pos = buf.len() as u64;
            buf.extend_from_slice(data);
            pos
        };
        let g0 = off(&mut blob, &e0_gate);
        let u0 = off(&mut blob, &e0_up);
        let d0 = off(&mut blob, &e0_down);
        let g1 = off(&mut blob, &e1_gate);
        let u1 = off(&mut blob, &e1_up);
        let d1 = off(&mut blob, &e1_down);
        let g2 = off(&mut blob, &e2_gate);
        let u2 = off(&mut blob, &e2_up);
        let d2 = off(&mut blob, &e2_down);
        std::fs::write(&shard, &blob)?;

        let span = |file_offset: u64, byte_len: usize| GgufTensorDiskSpan {
            shard_path: shard.clone(),
            file_offset,
            byte_len,
            quant_kind: GgmlQuantKind::Q4K,
            out_dim: 4,
            in_dim: 4,
        };
        let mut entries = HashMap::new();
        entries.insert(
            ExpertKey {
                layer_idx: 1,
                expert_id: 0,
            },
            GgufExpertDiskEntry {
                gate: span(g0, e0_gate.len()),
                up: Some(span(u0, e0_up.len())),
                down: span(d0, e0_down.len()),
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );
        entries.insert(
            ExpertKey {
                layer_idx: 1,
                expert_id: 1,
            },
            GgufExpertDiskEntry {
                gate: span(g1, e1_gate.len()),
                up: Some(span(u1, e1_up.len())),
                down: span(d1, e1_down.len()),
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );
        entries.insert(
            ExpertKey {
                layer_idx: 0,
                expert_id: 2,
            },
            GgufExpertDiskEntry {
                gate: span(g2, e2_gate.len()),
                up: Some(span(u2, e2_up.len())),
                down: span(d2, e2_down.len()),
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, Arc::clone(&engine))?;
        // Budget = 900B: holds (1,0)+(1,1)=864B; loading (0,2)=544B evicts (1,0) and (1,1).
        let mut pool = TieredExpertPool::with_nvme_byte_budget(0, 900, 0, backing);

        // Record layer 1 hot experts [0, 1], then evict them by resolving (0, 2).
        let _ = pool.resolve_gguf_experts_step(1, &[0, 1])?;
        let _ = pool.resolve_gguf_experts_step(0, &[2])?;
        assert!(!pool.ram_contains(ExpertKey {
            layer_idx: 1,
            expert_id: 0,
        }));
        assert!(!pool.ram_contains(ExpertKey {
            layer_idx: 1,
            expert_id: 1,
        }));

        // Submit non-blocking ReadAhead prefetch for layer 1 hot experts.
        // Remaining free budget is 900 - 544 = 356B, so (1,0) [352B] fits without evicting just-hit (0,2).
        let submitted = pool.prefetch_gguf_layer_hot_experts(1);
        assert_eq!(submitted, 1);

        // Drain async completions once background ReadAhead finishes.
        for _ in 0..500 {
            let _ = pool.drain_completed_gguf_prefetches();
            if pool.in_flight_gguf_prefetch_count() == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(pool.in_flight_gguf_prefetch_count(), 0);
        assert!(pool.ram_contains(ExpertKey {
            layer_idx: 1,
            expert_id: 0,
        }));
        assert!(pool.ram_contains(ExpertKey {
            layer_idx: 0,
            expert_id: 2,
        }));

        // Resolving layer 1 (1,0) must now hit RAM LRU without any new disk reads!
        let phys_before = engine.stats().physical_bytes_read;
        let tier3_before = pool.snapshot_stats().tier3_nvme_reads;
        let hits_before = pool.snapshot_stats().tier2_hits;
        let res = pool.resolve_gguf_experts_step(1, &[0])?;
        let c0 = res[0].as_ref().ok_or("missing prefetched (1,0)")?;
        assert_eq!(c0.gate_slice(), e0_gate.as_slice());
        assert_eq!(c0.up_slice(), e0_up.as_slice());
        assert_eq!(c0.down_slice(), e0_down.as_slice());
        assert_eq!(pool.snapshot_stats().tier3_nvme_reads, tier3_before);
        assert_eq!(engine.stats().physical_bytes_read, phys_before);
        assert_eq!(pool.snapshot_stats().tier2_hits, hits_before + 1);
        Ok(())
    }

    #[test]
    fn next_moe_layer_after_skips_dense_layers_for_alternating_models()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let shard = tmp.path().join("alternating_moe.gguf");
        let payload = vec![5u8; 128];
        let mut blob = Vec::new();
        let mut add_span = |data: &[u8]| -> GgufTensorDiskSpan {
            let off = blob.len() as u64;
            blob.extend_from_slice(data);
            GgufTensorDiskSpan {
                shard_path: shard.clone(),
                file_offset: off,
                byte_len: data.len(),
                quant_kind: GgmlQuantKind::Q4K,
                out_dim: 4,
                in_dim: 4,
            }
        };
        let mut entries = HashMap::new();
        for layer_idx in [0u16, 3, 6] {
            entries.insert(
                ExpertKey {
                    layer_idx,
                    expert_id: 0,
                },
                GgufExpertDiskEntry {
                    gate: add_span(&payload),
                    up: Some(add_span(&payload)),
                    down: add_span(&payload),
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                },
            );
        }
        std::fs::write(&shard, &blob)?;

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, engine)?;
        let pool = TieredExpertPool::with_nvme_byte_budget(0, 4096, 0, backing);

        assert_eq!(pool.next_moe_layer_after(0), Some(3));
        assert_eq!(pool.next_moe_layer_after(1), Some(3));
        assert_eq!(pool.next_moe_layer_after(3), Some(6));
        assert_eq!(pool.next_moe_layer_after(6), None);
        assert_eq!(pool.next_moe_layer_after(usize::MAX), None);

        let mut mem_pool = TieredExpertPool::new(0, 4, 256);
        mem_pool.record_layer_hot_experts(2, &[0]);
        mem_pool.record_layer_hot_experts(5, &[1]);
        assert_eq!(mem_pool.next_moe_layer_after(0), Some(2));
        assert_eq!(mem_pool.next_moe_layer_after(2), Some(5));
        assert_eq!(mem_pool.next_moe_layer_after(5), None);
        Ok(())
    }

    #[test]
    fn prefetch_depth_and_ram_byte_budget_prevent_oversubscription_and_thrashing()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let shard = tmp.path().join("budget_prefetch.gguf");
        let mut blob = Vec::new();
        let make_span = |blob_buf: &mut Vec<u8>, fill: u8, bytes: usize| -> GgufTensorDiskSpan {
            let off = blob_buf.len() as u64;
            blob_buf.extend(std::iter::repeat_n(fill, bytes));
            GgufTensorDiskSpan {
                shard_path: shard.clone(),
                file_offset: off,
                byte_len: bytes,
                quant_kind: GgmlQuantKind::Q4K,
                out_dim: 4,
                in_dim: 4,
            }
        };

        let mut entries = HashMap::new();
        // Layer 1 experts: 4 * 256B = 1024B total (96 + 96 + 64 = 256B each)
        for eid in 0..4u16 {
            entries.insert(
                ExpertKey {
                    layer_idx: 1,
                    expert_id: eid,
                },
                GgufExpertDiskEntry {
                    gate: make_span(&mut blob, 10 + eid as u8, 96),
                    up: Some(make_span(&mut blob, 20 + eid as u8, 96)),
                    down: make_span(&mut blob, 30 + eid as u8, 64),
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                },
            );
        }
        // Layer 0 hot expert (0,0): 512B (192 + 192 + 128); Layer 2 large expert (2,0): 896B (320 + 320 + 256)
        let layer0_entry = GgufExpertDiskEntry {
            gate: make_span(&mut blob, 77, 192),
            up: Some(make_span(&mut blob, 78, 192)),
            down: make_span(&mut blob, 79, 128),
            gate_bias: None,
            up_bias: None,
            down_bias: None,
        };
        entries.insert(
            ExpertKey {
                layer_idx: 0,
                expert_id: 0,
            },
            layer0_entry.clone(),
        );
        entries.insert(
            ExpertKey {
                layer_idx: 2,
                expert_id: 0,
            },
            GgufExpertDiskEntry {
                gate: make_span(&mut blob, 88, 320),
                up: Some(make_span(&mut blob, 89, 320)),
                down: make_span(&mut blob, 90, 256),
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        );
        std::fs::write(&shard, &blob)?;

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, engine)?;

        // 1. Verify prefetch_depth = 1 strictly bounds candidates to 1 even when RAM has space for 2.
        // Budget = 1024B:
        // - resolve(1, &[0..4]) loads 4*256 = 1024B
        // - resolve(2, &[0]) loads 896B, evicting all of layer 1
        // - resolve(0, &[0]) loads 512B, evicting (2,0), leaving 512B free (fits two 256B experts)
        let mut pool = TieredExpertPool::with_nvme_byte_budget(0, 1024, 0, backing);
        pool.set_lookahead_config(AdaptiveLookaheadConfig {
            initial_prefetch_depth: 1,
            ..AdaptiveLookaheadConfig::default()
        });
        let _ = pool.resolve_gguf_experts_step(1, &[0, 1, 2, 3])?;
        let _ = pool.resolve_gguf_experts_step(2, &[0])?;
        let _ = pool.resolve_gguf_experts_step(0, &[0])?;
        let submitted = pool.prefetch_gguf_layer_hot_experts(1);
        assert_eq!(submitted, 1);
        for _ in 0..500 {
            let _ = pool.drain_completed_gguf_prefetches();
            if pool.in_flight_gguf_prefetch_count() == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // 2. Increase prefetch_depth to 4: only 256B remains free (512 + 256 = 768; 1024 - 768 = 256B),
        //    so only 1 more 256B candidate fits without evicting just-hit (0,0) or unused prefetch!
        pool.set_lookahead_config(AdaptiveLookaheadConfig {
            initial_prefetch_depth: 4,
            ..AdaptiveLookaheadConfig::default()
        });
        let submitted2 = pool.prefetch_gguf_layer_hot_experts(1);
        assert_eq!(submitted2, 1);
        assert!(
            pool.ram_used_bytes()
                .saturating_add(pool.prefetch_in_flight_bytes())
                .saturating_add(pool.prefetch_completed_bytes())
                <= 1024
        );
        for _ in 0..500 {
            let _ = pool.drain_completed_gguf_prefetches();
            if pool.in_flight_gguf_prefetch_count() == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(pool.ram_used_bytes() <= 1024);
        assert!(pool.ram_contains(ExpertKey {
            layer_idx: 0,
            expert_id: 0,
        }));
        assert!(!pool.is_lookahead_degraded());

        // 3. Budget is now completely full (512 + 256 + 256 = 1024B) with active/unused slots -> 0 submitted.
        let submitted3 = pool.prefetch_gguf_layer_hot_experts(1);
        assert_eq!(submitted3, 0);

        // 4. Verify AsyncGgufPrefetcher bounds `completed` queue at PREFETCH_COMPLETED_CAPACITY (4).
        let backing_ref = Arc::new(NvmeExpertBacking::open_gguf_shards(
            HashMap::from([(
                ExpertKey {
                    layer_idx: 0,
                    expert_id: 0,
                },
                layer0_entry,
            )]),
            Arc::new(AsyncStorageEngine::new()?),
        )?);
        let prefetcher = AsyncGgufPrefetcher::spawn().ok_or("spawn prefetcher failed")?;
        let key0 = vec![ExpertKey {
            layer_idx: 0,
            expert_id: 0,
        }];
        for _ in 0..PREFETCH_COMPLETED_CAPACITY {
            assert!(prefetcher.try_submit(Arc::clone(&backing_ref), key0.clone(), 512));
            for _ in 0..500 {
                if prefetcher.pending_bytes().0 == 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert_eq!(prefetcher.completed_len(), PREFETCH_COMPLETED_CAPACITY);
        assert!(prefetcher.pending_bytes().1 > 0);
        // 5th submission must be rejected via backpressure while completed queue is full.
        assert!(!prefetcher.try_submit(Arc::clone(&backing_ref), key0, 512));
        let drained = prefetcher.drain_completed();
        assert_eq!(drained.len(), PREFETCH_COMPLETED_CAPACITY);
        assert_eq!(prefetcher.completed_len(), 0);
        assert_eq!(prefetcher.pending_bytes(), (0, 0));
        Ok(())
    }

    #[test]
    fn consecutive_prefetch_io_errors_trigger_lookahead_degraded()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let shard = tmp.path().join("failing_prefetch.gguf");
        let mut blob = Vec::new();
        let mut entries = HashMap::new();
        let mut add_expert = |layer_idx: u16, eid: u16, each_bytes: usize| {
            let mut mk = |val: u8| -> GgufTensorDiskSpan {
                let off = blob.len() as u64;
                blob.extend(std::iter::repeat_n(val, each_bytes));
                GgufTensorDiskSpan {
                    shard_path: shard.clone(),
                    file_offset: off,
                    byte_len: each_bytes,
                    quant_kind: GgmlQuantKind::Q4K,
                    out_dim: 4,
                    in_dim: 4,
                }
            };
            entries.insert(
                ExpertKey {
                    layer_idx,
                    expert_id: eid,
                },
                GgufExpertDiskEntry {
                    gate: mk(1),
                    up: Some(mk(2)),
                    down: mk(3),
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                },
            );
        };
        add_expert(0, 0, 128); // 384B
        add_expert(1, 0, 128); // 384B
        add_expert(2, 0, 192); // 576B
        std::fs::write(&shard, &blob)?;

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, engine)?;
        // Budget = 800B: (2,0) [576B] evicts (1,0) [384B], then (0,0) [384B] evicts (2,0), leaving 416B free for prefetch(1).
        let mut pool = TieredExpertPool::with_nvme_byte_budget(0, 800, 0, backing);
        let _ = pool.resolve_gguf_experts_step(1, &[0])?;
        let _ = pool.resolve_gguf_experts_step(2, &[0])?;
        let _ = pool.resolve_gguf_experts_step(0, &[0])?;
        assert!(!pool.ram_contains(ExpertKey {
            layer_idx: 1,
            expert_id: 0,
        }));

        // Truncate shard on disk so async ReadAhead Direct-IO fails with short-read InferError.
        std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&shard)?;

        for expected_err_count in 1..=MAX_CONSECUTIVE_PREFETCH_IO_ERRORS {
            let submitted = pool.prefetch_gguf_layer_hot_experts(1);
            assert_eq!(submitted, 1);
            for _ in 0..500 {
                let _ = pool.drain_completed_gguf_prefetches();
                if pool.in_flight_gguf_prefetch_count() == 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(pool.in_flight_gguf_prefetch_count(), 0);
            assert_eq!(pool.prefetch_io_errors(), u64::from(expected_err_count));
            assert_eq!(pool.consecutive_prefetch_io_errors(), expected_err_count);
            if expected_err_count < MAX_CONSECUTIVE_PREFETCH_IO_ERRORS {
                assert!(!pool.is_lookahead_degraded());
            }
        }

        assert!(pool.is_lookahead_degraded());
        assert_eq!(pool.prefetch_depth(), 0);
        assert!(
            pool.degradation_reason()
                .is_some_and(|r| r.contains("consecutive_prefetch_io_errors"))
        );
        // Once degraded, subsequent prefetch calls do zero work.
        assert_eq!(pool.prefetch_gguf_layer_hot_experts(1), 0);
        Ok(())
    }

    #[test]
    fn in_flight_prefetch_superseded_by_due_parked_does_not_penalize_ratio()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let shard = tmp.path().join("superseded_prefetch.gguf");
        let e0_gate = vec![41u8; 128];
        let e0_up = vec![42u8; 128];
        let e0_down = vec![43u8; 128];
        let mut blob = Vec::new();
        blob.extend_from_slice(&e0_gate);
        blob.extend_from_slice(&e0_up);
        blob.extend_from_slice(&e0_down);
        std::fs::write(&shard, &blob)?;

        let span = |file_offset: u64, byte_len: usize| GgufTensorDiskSpan {
            shard_path: shard.clone(),
            file_offset,
            byte_len,
            quant_kind: GgmlQuantKind::Q4K,
            out_dim: 4,
            in_dim: 4,
        };
        let key = ExpertKey {
            layer_idx: 1,
            expert_id: 0,
        };
        let entries = HashMap::from([(
            key,
            GgufExpertDiskEntry {
                gate: span(0, 128),
                up: Some(span(128, 128)),
                down: span(256, 128),
                gate_bias: None,
                up_bias: None,
                down_bias: None,
            },
        )]);

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, engine)?;
        let mut pool = TieredExpertPool::with_nvme_byte_budget(0, 4096, 0, backing);

        // Simulate key currently in-flight while DueParked demand read resolves it synchronously.
        pool.in_flight_prefetch_keys.insert(key, 1);
        let res = pool.resolve_gguf_experts_step(1, &[0])?;
        assert!(res[0].is_some());
        assert!(pool.ram_contains(key));

        // Now deliver the late async prefetch completion for the same key.
        let prefetcher = AsyncGgufPrefetcher::spawn().ok_or("spawn prefetcher failed")?;
        let buf = AlignedIoBuffer::new(384)?;
        if let Ok(mut guard) = prefetcher.state.lock() {
            guard.completed.push(PrefetchBatchDone {
                epoch: 1,
                keys: vec![key],
                result: Ok(vec![LoadedNvmeExpert {
                    key,
                    nvme_bytes_read: 384,
                    payload: RamInsertPayload {
                        ggml_type: 12,
                        gate_bytes: 128,
                        up_bytes: 128,
                        down_bytes: 128,
                        buffer: Arc::new(buf),
                        gguf_meta: None,
                    },
                }]),
            });
        }
        pool.async_prefetcher = Some(prefetcher);

        let inserted = pool.drain_completed_gguf_prefetches();
        assert_eq!(inserted, 0);
        assert_eq!(pool.in_flight_gguf_prefetch_count(), 0);
        assert_eq!(pool.prefetched_count(), 0);
        assert!(pool.unused_prefetches.is_empty());
        assert!(!pool.is_lookahead_degraded());
        Ok(())
    }

    #[test]
    fn stale_cancelled_prefetch_completion_does_not_remove_newer_epoch_in_flight_key()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut pool = TieredExpertPool::new_with_ram_byte_budget(0, 4096, 0);
        let key = ExpertKey {
            layer_idx: 1,
            expert_id: 0,
        };
        let old_epoch = pool.next_prefetch_epoch;
        pool.in_flight_prefetch_keys.insert(key, old_epoch);
        let _ = pool.pause_and_cancel_read_ahead();
        pool.resume_read_ahead();
        let new_epoch = pool.next_prefetch_epoch;
        assert_ne!(old_epoch, new_epoch);
        pool.in_flight_prefetch_keys.insert(key, new_epoch);

        let prefetcher = AsyncGgufPrefetcher::spawn().ok_or("spawn prefetcher failed")?;
        let stale_buf = AlignedIoBuffer::new(384)?;
        if let Ok(mut guard) = prefetcher.state.lock() {
            // Stale cancelled batch + stale error + stale Ok from `old_epoch` must all be ignored.
            guard.completed.push(PrefetchBatchDone {
                epoch: old_epoch,
                keys: vec![key],
                result: Err(ReadMissesError::Cancelled),
            });
            guard.completed.push(PrefetchBatchDone {
                epoch: old_epoch,
                keys: vec![key],
                result: Err(ReadMissesError::Infer(InferError::Cancelled)),
            });
            guard.completed.push(PrefetchBatchDone {
                epoch: old_epoch,
                keys: vec![key],
                result: Ok(vec![LoadedNvmeExpert {
                    key,
                    nvme_bytes_read: 384,
                    payload: RamInsertPayload {
                        ggml_type: 12,
                        gate_bytes: 128,
                        up_bytes: 128,
                        down_bytes: 128,
                        buffer: Arc::new(stale_buf),
                        gguf_meta: None,
                    },
                }]),
            });
        }
        pool.async_prefetcher = Some(prefetcher);

        let inserted_stale = pool.drain_completed_gguf_prefetches();
        assert_eq!(inserted_stale, 0);
        assert_eq!(pool.in_flight_gguf_prefetch_count(), 1);
        assert_eq!(pool.in_flight_prefetch_keys.get(&key).copied(), Some(new_epoch));
        assert_eq!(pool.prefetch_io_errors(), 0);
        assert!(!pool.ram_contains(key));

        // Now deliver the matching `new_epoch` completion and verify clean removal + RAM insert.
        let fresh_buf = AlignedIoBuffer::new(384)?;
        if let Some(ref prefetcher) = pool.async_prefetcher
            && let Ok(mut guard) = prefetcher.state.lock()
        {
            guard.completed.push(PrefetchBatchDone {
                epoch: new_epoch,
                keys: vec![key],
                result: Ok(vec![LoadedNvmeExpert {
                    key,
                    nvme_bytes_read: 384,
                    payload: RamInsertPayload {
                        ggml_type: 12,
                        gate_bytes: 128,
                        up_bytes: 128,
                        down_bytes: 128,
                        buffer: Arc::new(fresh_buf),
                        gguf_meta: None,
                    },
                }]),
            });
        }
        let inserted_fresh = pool.drain_completed_gguf_prefetches();
        assert_eq!(inserted_fresh, 1);
        assert_eq!(pool.in_flight_gguf_prefetch_count(), 0);
        assert!(pool.ram_contains(key));
        Ok(())
    }

    #[test]
    fn explicit_prefetch_coalesces_in_flight_reads_without_sleep_or_duplicate_io()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let shard = tmp.path().join("explicit_coalesce.gguf");
        let mut blob = Vec::new();
        let mut entries = HashMap::new();
        for eid in 0..4u16 {
            let base = blob.len() as u64;
            let g = vec![(10 + eid) as u8; 128];
            let u = vec![(20 + eid) as u8; 128];
            let d = vec![(30 + eid) as u8; 128];
            blob.extend_from_slice(&g);
            blob.extend_from_slice(&u);
            blob.extend_from_slice(&d);
            let span = |offset: u64, byte_len: usize| GgufTensorDiskSpan {
                shard_path: shard.clone(),
                file_offset: offset,
                byte_len,
                quant_kind: GgmlQuantKind::Q4K,
                out_dim: 4,
                in_dim: 4,
            };
            entries.insert(
                ExpertKey {
                    layer_idx: 0,
                    expert_id: eid,
                },
                GgufExpertDiskEntry {
                    gate: span(base, 128),
                    up: Some(span(base + 128, 128)),
                    down: span(base + 256, 128),
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                },
            );
        }
        std::fs::write(&shard, &blob)?;

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, Arc::clone(&engine))?;
        let mut pool = TieredExpertPool::with_nvme_byte_budget(0, 8192, 0, backing);

        // Submit exact same-layer miss prefetch for experts 0 and 1.
        assert!(pool.prefetch_explicit_experts(0, &[0, 1], false));
        // Duplicate submission for already in-flight keys must be filtered out.
        assert!(!pool.prefetch_explicit_experts(0, &[0, 1], false));
        assert!(!pool.prefetch_explicit_experts(0, &[0, 1], true));

        // Immediately resolve without any sleep: wait_for_in_flight_matching uses Condvar
        // and coalesces the in-flight async batch into RAM with zero duplicate Tier-3 sync reads.
        let resolved = pool.resolve_gguf_experts_step(0, &[0, 1])?;
        assert_eq!(resolved.len(), 2);
        let exp0 = resolved[0].as_ref().ok_or("missing expert 0")?;
        let exp1 = resolved[1].as_ref().ok_or("missing expert 1")?;
        assert_eq!(exp0.gate_slice(), &[10u8; 128]);
        assert_eq!(exp1.gate_slice(), &[11u8; 128]);
        // Each exact-miss expert incurred exactly one Tier-3 NVMe read (zero duplicate Direct-IO).
        assert_eq!(pool.snapshot_stats().tier3_nvme_reads, 2);
        // Either already completed before wait or coalesced during wait — either way zero duplicate Direct-IO.
        assert_eq!(pool.in_flight_gguf_prefetch_count(), 0);
        assert!(pool.ram_contains(ExpertKey { layer_idx: 0, expert_id: 0 }));
        assert!(pool.ram_contains(ExpertKey { layer_idx: 0, expert_id: 1 }));
        // Already resident experts are skipped by subsequent explicit prefetch requests.
        assert!(!pool.prefetch_explicit_experts(0, &[0, 1], true));

        // Verify Condvar coalescing explicitly even when worker batch is held behind a speculative submission.
        assert!(pool.prefetch_explicit_experts(0, &[2], true));
        assert!(pool.prefetch_explicit_experts(0, &[3], false));
        let resolved23 = pool.resolve_gguf_experts_step(0, &[3, 2])?;
        assert_eq!(
            resolved23[0].as_ref().ok_or("missing expert 3")?.gate_slice(),
            &[13u8; 128]
        );
        assert_eq!(
            resolved23[1].as_ref().ok_or("missing expert 2")?.gate_slice(),
            &[12u8; 128]
        );
        // Expert 3 (exact) adds 1 Tier-3 read; expert 2 (speculative) was coalesced with zero duplicate sync read.
        assert_eq!(pool.snapshot_stats().tier3_nvme_reads, 3);
        Ok(())
    }

    #[test]
    fn speculative_prefetch_sliding_window_backs_off_and_auto_recovers_after_cooldown()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let shard = tmp.path().join("sliding_backoff.gguf");
        let mut blob = Vec::new();
        let mut entries = HashMap::new();
        for eid in 0..16u16 {
            let base = blob.len() as u64;
            blob.extend_from_slice(&vec![eid as u8; 384]);
            let span = |offset: u64, byte_len: usize| GgufTensorDiskSpan {
                shard_path: shard.clone(),
                file_offset: offset,
                byte_len,
                quant_kind: GgmlQuantKind::Q4K,
                out_dim: 4,
                in_dim: 4,
            };
            entries.insert(
                ExpertKey {
                    layer_idx: 1,
                    expert_id: eid,
                },
                GgufExpertDiskEntry {
                    gate: span(base, 128),
                    up: Some(span(base + 128, 128)),
                    down: span(base + 256, 128),
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                },
            );
        }
        std::fs::write(&shard, &blob)?;

        let engine = Arc::new(AsyncStorageEngine::new()?);
        let backing = NvmeExpertBacking::open_gguf_shards(entries, engine)?;
        let mut pool = TieredExpertPool::with_nvme_byte_budget(0, 65536, 0, backing);

        // Drive SPECULATIVE_PREFETCH_MIN_SAMPLES unused speculative outcomes to trigger backoff.
        for eid in 0..SPECULATIVE_PREFETCH_MIN_SAMPLES as u16 {
            let k = ExpertKey {
                layer_idx: 1,
                expert_id: eid,
            };
            pool.speculative_guard.pending_keys.insert(k);
        }
        // Step on layer 1 uses expert 15 only -> settles 0..8 as speculative misses!
        let _ = pool.resolve_gguf_experts_step(1, &[15])?;
        assert!(pool.speculative_window_hit_rate() < SPECULATIVE_PREFETCH_MIN_HIT_RATE);
        let cooldown = pool.speculative_backoff_remaining();
        assert_eq!(cooldown, SPECULATIVE_BACKOFF_BASE_STEPS);
        // Must NOT permanently latch `lookahead_degraded`.
        assert!(!pool.is_lookahead_degraded());

        // Exact same-layer prefetch is NEVER blocked by speculative backoff.
        assert!(pool.prefetch_explicit_experts(1, &[10], false));
        let _ = pool.resolve_gguf_experts_step(1, &[10])?;

        // During cooldown steps, speculative submissions are throttled.
        for _ in 0..cooldown {
            assert!(!pool.prefetch_explicit_experts(1, &[11], true));
        }
        assert_eq!(pool.speculative_backoff_remaining(), 0);

        // Next call auto-probes and submits speculative prefetch again!
        assert!(pool.prefetch_explicit_experts(1, &[11], true));
        // When the probed speculative expert hits, backoff streak resets cleanly.
        let hit_res = pool.resolve_gguf_experts_step(1, &[11])?;
        assert!(hit_res[0].is_some());
        assert_eq!(pool.speculative_backoff_remaining(), 0);
        assert!(pool.speculative_window_hit_rate() > 0.0);
        // Subsequent speculative submission succeeds immediately without cooldown.
        assert!(pool.prefetch_explicit_experts(1, &[12], true));
        let hit_res2 = pool.resolve_gguf_experts_step(1, &[12])?;
        assert!(hit_res2[0].is_some());
        Ok(())
    }
}
