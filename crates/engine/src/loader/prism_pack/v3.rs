//! `.prism v3` format extensions: `ExpertLayoutTable` (16 KiB-aligned single-expert blobs),
//! deterministic `O1LookupTable` (`PLE` / `Engram`), and offline `expert_heat.bin` layout
//! optimization for Safetensors `.prism` containers.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use prism_hal::PRISM_STORAGE_ALIGN_BYTES;
use prism_protocol::PRISM_FORMAT_VERSION;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::InferError;

use super::{
    PRISM_PAGE_ALIGN, PrismReader, StreamingPrismWriter, align_up, build_artifact_meta,
    hex_encode, read_u32_le, read_u64_le,
};

/// 4-byte binary magic for the `.prism v3` 32-byte extended header at file offset `64..96`.
pub(super) const V3_EXT_HEADER_MAGIC: &[u8; 4] = b"PV3X";
/// Size of the `.prism v3` extended header placed immediately after the 64B base header.
pub(super) const V3_EXT_HEADER_BYTES: usize = 32;
/// Legacy binary record size for `.prism v3` `ExpertLayoutTable` entries.
pub(super) const EXPERT_LAYOUT_LEGACY_RECORD_BYTES: usize = 56;
/// Binary record size for each `ExpertLayoutTable` entry (with per-projection `ggml_type`).
pub(super) const EXPERT_LAYOUT_RECORD_BYTES: usize = 72;
/// Binary record size for each `O1LookupTable` entry.
pub(super) const O1_LOOKUP_RECORD_BYTES: usize = 24;

/// Bounded streaming copy buffer size (`4 MiB`, strictly `<= 16 MiB` redline).
pub const V3_STREAM_COPY_BUFFER_BYTES: usize = 4 * 1024 * 1024;
const MAX_STREAM_BUFFER_LIMIT: usize = 16 * 1024 * 1024;

const HEAT_MAGIC: &[u8; 4] = b"EXHT";
const HEAT_VERSION: u32 = 1;
const HEAT_HEADER_BYTES: usize = 16;
const HEAT_RECORD_BYTES: usize = 16;

/// Contiguous single-expert `(gate + up + down)` blob span inside a `.prism v3` container.
///
/// Both `file_offset` and `byte_len` are strictly aligned to `16384` bytes (`PRISM_STORAGE_ALIGN_BYTES`)
/// so `AsyncStorageEngine` can load an entire expert in a single Direct-IO operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBlobSpan {
    pub file_offset: u64,
    pub byte_len: u64,
    pub ggml_type: u32,
    pub gate_bytes: u64,
    pub up_bytes: u64,
    pub down_bytes: u64,
    pub heat_rank: u32,
    #[serde(default)]
    pub gate_ggml_type: u32,
    #[serde(default)]
    pub up_ggml_type: u32,
    #[serde(default)]
    pub down_ggml_type: u32,
}

impl ExpertBlobSpan {
    /// Total unpadded payload bytes (`gate_bytes + up_bytes + down_bytes`).
    #[must_use]
    pub const fn payload_bytes(&self) -> u64 {
        self.gate_bytes
            .saturating_add(self.up_bytes)
            .saturating_add(self.down_bytes)
    }

    /// Byte offset of the `up` projection within the contiguous expert blob.
    #[must_use]
    pub const fn up_rel_offset(&self) -> u64 {
        self.gate_bytes
    }

    /// Byte offset of the `down` projection within the contiguous expert blob.
    #[must_use]
    pub const fn down_rel_offset(&self) -> u64 {
        self.gate_bytes.saturating_add(self.up_bytes)
    }
}

/// Entry pairing `(layer_idx, expert_id)` with its [`ExpertBlobSpan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLayoutEntry {
    pub layer_idx: u16,
    pub expert_id: u16,
    pub span: ExpertBlobSpan,
}

/// `.prism v3` metadata table mapping `(layer_idx, expert_id) -> ExpertBlobSpan`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpertLayoutTable {
    entries: BTreeMap<(u16, u16), ExpertBlobSpan>,
}

impl ExpertLayoutTable {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, layer_idx: u16, expert_id: u16, span: ExpertBlobSpan) {
        self.entries.insert((layer_idx, expert_id), span);
    }

    #[must_use]
    pub fn get(&self, layer_idx: u16, expert_id: u16) -> Option<&ExpertBlobSpan> {
        self.entries.get(&(layer_idx, expert_id))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = ((u16, u16), &ExpertBlobSpan)> {
        self.entries.iter().map(|(&k, v)| (k, v))
    }

    /// Returns all experts for `layer_idx` ordered by physical `file_offset` ascending
    /// (which after `optimize_prism_v3_layout` places hottest experts at the front).
    #[must_use]
    pub fn layer_experts_by_offset(&self, layer_idx: u16) -> Vec<(u16, ExpertBlobSpan)> {
        let mut out: Vec<(u16, ExpertBlobSpan)> = self
            .entries
            .iter()
            .filter(|&(&(l, _), _)| l == layer_idx)
            .map(|(&(_, e), &span)| (e, span))
            .collect();
        out.sort_by_key(|(eid, span)| (span.file_offset, *eid));
        out
    }

    /// Encodes all records into binary format for `.prism v3` serialization.
    pub(super) fn encode_records(&self) -> Vec<u8> {
        let mut ordered: Vec<((u16, u16), &ExpertBlobSpan)> =
            self.entries.iter().map(|(&k, v)| (k, v)).collect();
        ordered.sort_by_key(|((l, e), s)| (*l, s.file_offset, *e));
        let mut buf = Vec::with_capacity(ordered.len() * EXPERT_LAYOUT_RECORD_BYTES);
        for ((layer_idx, expert_id), span) in ordered {
            buf.extend_from_slice(&layer_idx.to_le_bytes());
            buf.extend_from_slice(&expert_id.to_le_bytes());
            buf.extend_from_slice(&span.ggml_type.to_le_bytes());
            buf.extend_from_slice(&span.file_offset.to_le_bytes());
            buf.extend_from_slice(&span.byte_len.to_le_bytes());
            buf.extend_from_slice(&span.gate_bytes.to_le_bytes());
            buf.extend_from_slice(&span.up_bytes.to_le_bytes());
            buf.extend_from_slice(&span.down_bytes.to_le_bytes());
            buf.extend_from_slice(&span.heat_rank.to_le_bytes());
            buf.extend_from_slice(&span.gate_ggml_type.to_le_bytes());
            buf.extend_from_slice(&span.up_ggml_type.to_le_bytes());
            buf.extend_from_slice(&span.down_ggml_type.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
        buf
    }

    pub(super) fn decode_records(slice: &[u8], count: usize, file_len: u64) -> Result<Self, InferError> {
        Self::decode_records_with_stride(slice, count, file_len, EXPERT_LAYOUT_RECORD_BYTES)
    }

    pub(super) fn decode_legacy_records(
        slice: &[u8],
        count: usize,
        file_len: u64,
    ) -> Result<Self, InferError> {
        Self::decode_records_with_stride(slice, count, file_len, EXPERT_LAYOUT_LEGACY_RECORD_BYTES)
    }

    fn decode_records_with_stride(
        slice: &[u8],
        count: usize,
        file_len: u64,
        stride: usize,
    ) -> Result<Self, InferError> {
        let expected_bytes = count
            .checked_mul(stride)
            .ok_or_else(|| InferError::InvalidArtifact(".prism v3 ExpertLayoutTable overflow".to_owned()))?;
        if slice.len() != expected_bytes {
            return Err(InferError::InvalidArtifact(format!(
                ".prism v3 ExpertLayoutTable size mismatch: {} != {expected_bytes}",
                slice.len()
            )));
        }
        let align = PRISM_STORAGE_ALIGN_BYTES as u64;
        let mut table = Self::new();
        for i in 0..count {
            let rec = &slice[i * stride..(i + 1) * stride];
            let layer_idx = u16::from_le_bytes([rec[0], rec[1]]);
            let expert_id = u16::from_le_bytes([rec[2], rec[3]]);
            let ggml_type = read_u32_le(rec, 4);
            let file_offset = read_u64_le(rec, 8);
            let byte_len = read_u64_le(rec, 16);
            let gate_bytes = read_u64_le(rec, 24);
            let up_bytes = read_u64_le(rec, 32);
            let down_bytes = read_u64_le(rec, 40);
            let heat_rank = read_u32_le(rec, 48);
            let (gate_ggml_type, up_ggml_type, down_ggml_type) =
                if stride >= EXPERT_LAYOUT_RECORD_BYTES {
                    (read_u32_le(rec, 52), read_u32_le(rec, 56), read_u32_le(rec, 60))
                } else {
                    (
                        if gate_bytes > 0 { ggml_type } else { 0 },
                        if up_bytes > 0 { ggml_type } else { 0 },
                        if down_bytes > 0 { ggml_type } else { 0 },
                    )
                };

            if !file_offset.is_multiple_of(align) || !byte_len.is_multiple_of(align) {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism v3 expert ({layer_idx}, {expert_id}) span ({file_offset}, {byte_len}) is not 16KB aligned"
                )));
            }
            let payload_sum = gate_bytes
                .checked_add(up_bytes)
                .and_then(|s| s.checked_add(down_bytes))
                .ok_or_else(|| {
                    InferError::InvalidArtifact(format!(
                        ".prism v3 expert ({layer_idx}, {expert_id}) payload size overflow"
                    ))
                })?;
            if payload_sum > byte_len {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism v3 expert ({layer_idx}, {expert_id}) payload {payload_sum} > byte_len {byte_len}"
                )));
            }
            let end = file_offset.checked_add(byte_len).ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    ".prism v3 expert ({layer_idx}, {expert_id}) offset overflow"
                ))
            })?;
            if end > file_len {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism v3 expert ({layer_idx}, {expert_id}) span {file_offset}..{end} exceeds file len {file_len}"
                )));
            }
            table.insert(
                layer_idx,
                expert_id,
                ExpertBlobSpan {
                    file_offset,
                    byte_len,
                    ggml_type,
                    gate_bytes,
                    up_bytes,
                    down_bytes,
                    heat_rank,
                    gate_ggml_type,
                    up_ggml_type,
                    down_ggml_type,
                },
            );
        }
        Ok(table)
    }
}

/// Deterministic O(1) lookup table kind for `PLE` (Per-Layer Embedding) and `Engram` tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u32)]
pub enum O1TableKind {
    Ple = 0,
    Engram = 1,
}

impl O1TableKind {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn from_u32(raw: u32) -> Result<Self, InferError> {
        match raw {
            0 => Ok(Self::Ple),
            1 => Ok(Self::Engram),
            other => Err(InferError::InvalidArtifact(format!(
                "unsupported .prism v3 O1TableKind {other}"
            ))),
        }
    }
}

/// Byte span returned by deterministic O(1) lookup `(table_kind, token_id) -> (file_offset, byte_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct O1LookupSpan {
    pub file_offset: u64,
    pub byte_len: u64,
}

/// Deterministic O(1) offset lookup table `(table_kind, token_id) -> (file_offset, byte_len)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct O1LookupTable {
    ple_dense: Vec<Option<O1LookupSpan>>,
    engram_dense: Vec<Option<O1LookupSpan>>,
    sparse: HashMap<(O1TableKind, u32), O1LookupSpan>,
    count: usize,
}

const MAX_DENSE_O1_SLOTS: usize = 512_000;

impl O1LookupTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, table_kind: O1TableKind, token_id: u32, span: O1LookupSpan) {
        let idx = token_id as usize;
        if idx < MAX_DENSE_O1_SLOTS {
            let dense = match table_kind {
                O1TableKind::Ple => &mut self.ple_dense,
                O1TableKind::Engram => &mut self.engram_dense,
            };
            if idx >= dense.len() {
                dense.resize(idx + 1, None);
            }
            if dense[idx].replace(span).is_none() {
                self.count += 1;
            }
        } else if self.sparse.insert((table_kind, token_id), span).is_none() {
            self.count += 1;
        }
    }

    /// Deterministic O(1) lookup for `(table_kind, token_id)`.
    #[must_use]
    pub fn get(&self, table_kind: O1TableKind, token_id: u32) -> Option<O1LookupSpan> {
        let idx = token_id as usize;
        if idx < MAX_DENSE_O1_SLOTS {
            let dense = match table_kind {
                O1TableKind::Ple => &self.ple_dense,
                O1TableKind::Engram => &self.engram_dense,
            };
            dense.get(idx).copied().flatten()
        } else {
            self.sparse.get(&(table_kind, token_id)).copied()
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterates over all entries in deterministic `(table_kind, token_id)` order.
    pub fn entries_sorted(&self) -> Vec<(O1TableKind, u32, O1LookupSpan)> {
        let mut out = Vec::with_capacity(self.count);
        for (kind, dense) in [
            (O1TableKind::Ple, &self.ple_dense),
            (O1TableKind::Engram, &self.engram_dense),
        ] {
            for (idx, maybe_span) in dense.iter().enumerate() {
                if let Some(span) = maybe_span {
                    out.push((kind, idx as u32, *span));
                }
            }
        }
        let mut sparse_vec: Vec<_> = self
            .sparse
            .iter()
            .map(|(&(kind, tok), &span)| (kind, tok, span))
            .collect();
        sparse_vec.sort_by_key(|(k, t, _)| (*k, *t));
        out.extend(sparse_vec);
        out
    }

    pub(super) fn encode_records(&self) -> Vec<u8> {
        let sorted = self.entries_sorted();
        let mut buf = Vec::with_capacity(sorted.len() * O1_LOOKUP_RECORD_BYTES);
        for (kind, token_id, span) in sorted {
            buf.extend_from_slice(&kind.as_u32().to_le_bytes());
            buf.extend_from_slice(&token_id.to_le_bytes());
            buf.extend_from_slice(&span.file_offset.to_le_bytes());
            buf.extend_from_slice(&span.byte_len.to_le_bytes());
        }
        buf
    }

    pub(super) fn decode_records(slice: &[u8], count: usize, file_len: u64) -> Result<Self, InferError> {
        let expected_bytes = count
            .checked_mul(O1_LOOKUP_RECORD_BYTES)
            .ok_or_else(|| InferError::InvalidArtifact(".prism v3 O1LookupTable overflow".to_owned()))?;
        if slice.len() != expected_bytes {
            return Err(InferError::InvalidArtifact(format!(
                ".prism v3 O1LookupTable size mismatch: {} != {expected_bytes}",
                slice.len()
            )));
        }
        let mut table = Self::new();
        for i in 0..count {
            let rec = &slice[i * O1_LOOKUP_RECORD_BYTES..(i + 1) * O1_LOOKUP_RECORD_BYTES];
            let kind = O1TableKind::from_u32(read_u32_le(rec, 0))?;
            let token_id = read_u32_le(rec, 4);
            let file_offset = read_u64_le(rec, 8);
            let byte_len = read_u64_le(rec, 16);
            let end = file_offset.checked_add(byte_len).ok_or_else(|| {
                InferError::InvalidArtifact(".prism v3 O1LookupTable span overflow".to_owned())
            })?;
            if end > file_len {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism v3 O1LookupTable span {file_offset}..{end} exceeds file len {file_len}"
                )));
            }
            table.insert(
                kind,
                token_id,
                O1LookupSpan {
                    file_offset,
                    byte_len,
                },
            );
        }
        Ok(table)
    }
}

/// Compact runtime heat record persisted in `expert_heat.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertHeatRecord {
    pub layer_idx: u16,
    pub expert_id: u16,
    pub hit_count: u64,
}

/// Writes `expert_heat.bin` records atomically for offline `.prism v3` layout optimization.
pub fn write_expert_heat_file(path: &Path, records: &[ExpertHeatRecord]) -> Result<(), InferError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
    let mut f = File::create(&tmp)?;
    f.write_all(HEAT_MAGIC)?;
    f.write_all(&HEAT_VERSION.to_le_bytes())?;
    f.write_all(&(records.len() as u64).to_le_bytes())?;
    for rec in records {
        f.write_all(&rec.layer_idx.to_le_bytes())?;
        f.write_all(&rec.expert_id.to_le_bytes())?;
        f.write_all(&0u32.to_le_bytes())?;
        f.write_all(&rec.hit_count.to_le_bytes())?;
    }
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Reads `expert_heat.bin` records written by [`write_expert_heat_file`].
pub fn read_expert_heat_file(path: &Path) -> Result<Vec<ExpertHeatRecord>, InferError> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < HEAT_HEADER_BYTES {
        return Err(InferError::InvalidArtifact(format!(
            "expert_heat file {} truncated ({} < {HEAT_HEADER_BYTES})",
            path.display(),
            bytes.len()
        )));
    }
    if &bytes[0..4] != HEAT_MAGIC {
        return Err(InferError::InvalidArtifact(format!(
            "invalid expert_heat magic in {}",
            path.display()
        )));
    }
    let ver = read_u32_le(&bytes, 4);
    if ver != HEAT_VERSION {
        return Err(InferError::InvalidArtifact(format!(
            "unsupported expert_heat version {ver}"
        )));
    }
    let count = usize::try_from(read_u64_le(&bytes, 8))
        .map_err(|_| InferError::InvalidArtifact("expert_heat record count overflow".to_owned()))?;
    let expected = HEAT_HEADER_BYTES + count.saturating_mul(HEAT_RECORD_BYTES);
    if bytes.len() < expected {
        return Err(InferError::InvalidArtifact(format!(
            "expert_heat file {} truncated ({} < {expected})",
            path.display(),
            bytes.len()
        )));
    }
    let mut records = Vec::with_capacity(count);
    for i in 0..count {
        let off = HEAT_HEADER_BYTES + i * HEAT_RECORD_BYTES;
        let layer_idx = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let expert_id = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
        let hit_count = read_u64_le(&bytes, off + 8);
        records.push(ExpertHeatRecord {
            layer_idx,
            expert_id,
            hit_count,
        });
    }
    Ok(records)
}

/// Summary report emitted by [`optimize_prism_v3_layout`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrismV3OptimizeReport {
    pub source_path: PathBuf,
    pub output_path: PathBuf,
    pub format_version: u32,
    pub layers_optimized: usize,
    pub experts_reordered: usize,
    pub heat_records_loaded: usize,
    pub total_file_bytes: u64,
}

fn stream_copy_range_with_hash(
    src: &mut File,
    src_offset: u64,
    byte_len: u64,
    dst: &mut dyn Write,
    copy_buf: &mut [u8],
    hasher: &mut Sha256,
) -> Result<(), InferError> {
    src.seek(SeekFrom::Start(src_offset))?;
    let mut rem = byte_len;
    while rem > 0 {
        let want = usize::try_from(rem)
            .unwrap_or(copy_buf.len())
            .min(copy_buf.len());
        src.read_exact(&mut copy_buf[..want])?;
        hasher.update(&copy_buf[..want]);
        dst.write_all(&copy_buf[..want])?;
        rem -= want as u64;
    }
    Ok(())
}

/// Reads `expert_heat.bin` and rewrites a `.prism v3` file into `out_prism`, ordering hot experts
/// contiguously at the front of each layer for sequential NVMe prefetching while preserving exact
/// raw bytes and `16KB` alignment.
pub fn optimize_prism_v3_layout(
    src_prism: &Path,
    heat_path: &Path,
    out_prism: &Path,
) -> Result<PrismV3OptimizeReport, InferError> {
    const {
        assert!(V3_STREAM_COPY_BUFFER_BYTES <= MAX_STREAM_BUFFER_LIMIT);
    }
    let reader = PrismReader::open(src_prism)?;
    if reader.format_version() != PRISM_FORMAT_VERSION {
        return Err(InferError::InvalidArtifact(format!(
            "optimize_prism_v3_layout requires .prism v{PRISM_FORMAT_VERSION}, got v{}",
            reader.format_version()
        )));
    }
    if reader.expert_layout().is_empty() {
        return Err(InferError::InvalidArtifact(format!(
            "source .prism {} contains no ExpertLayoutTable entries to optimize",
            src_prism.display()
        )));
    }

    let heat_records = read_expert_heat_file(heat_path)?;
    let mut heat_map: HashMap<(u16, u16), u64> = HashMap::with_capacity(heat_records.len());
    for rec in &heat_records {
        let entry = heat_map.entry((rec.layer_idx, rec.expert_id)).or_insert(0);
        *entry = entry.saturating_add(rec.hit_count);
    }

    let mut by_layer: BTreeMap<u16, Vec<(u16, ExpertBlobSpan)>> = BTreeMap::new();
    for ((layer_idx, expert_id), &span) in reader.expert_layout().iter() {
        by_layer
            .entry(layer_idx)
            .or_default()
            .push((expert_id, span));
    }

    let tensor_names = reader.tensor_names();
    let mut src_file = File::open(src_prism)?;
    let mut copy_buf = vec![0u8; V3_STREAM_COPY_BUFFER_BYTES];
    let mut hasher = Sha256::new();
    hasher.update(b"prism.v3.optimize_layout\0");

    let mut meta = reader.metadata().clone();
    meta.format_version = PRISM_FORMAT_VERSION;
    let mut writer = StreamingPrismWriter::begin(out_prism, &tensor_names, &meta, true)?;

    // 1. Copy standard tensor sections (preserving encoding, shape, and scales) and remap O(1) offsets.
    let mut tensor_offset_remap: Vec<(u64, u64, u64)> = Vec::new();
    for (idx, name) in tensor_names.iter().enumerate() {
        let Some(entry) = reader.entry(name) else {
            continue;
        };
        if entry.scales_len > 0 {
            let new_data_off = writer.write_streaming_quantized_sections(
                super::StreamingQuantizedSpec {
                    idx,
                    shape: &entry.shape,
                    encoding: entry.encoding,
                    group_size: entry.group_size,
                    wht_block_size: entry.wht_block_size,
                    data_len: entry.data_len,
                    scales_len: entry.scales_len,
                },
                |is_scales, dst| {
                    let (off, len) = if is_scales {
                        (entry.scales_offset, entry.scales_len)
                    } else {
                        (entry.data_offset, entry.data_len)
                    };
                    stream_copy_range_with_hash(
                        &mut src_file,
                        off,
                        len,
                        dst,
                        &mut copy_buf,
                        &mut hasher,
                    )
                },
            )?;
            tensor_offset_remap.push((entry.data_offset, entry.data_len, new_data_off));
        } else {
            let new_data_off = writer.write_streaming_single_section(
                idx,
                &entry.shape,
                entry.encoding,
                entry.data_len,
                |dst| {
                    stream_copy_range_with_hash(
                        &mut src_file,
                        entry.data_offset,
                        entry.data_len,
                        dst,
                        &mut copy_buf,
                        &mut hasher,
                    )
                },
            )?;
            if let Some(raw_ty) = entry.raw_ggml_type {
                writer.set_descriptor_raw_ggml_type(idx, raw_ty);
            }
            tensor_offset_remap.push((entry.data_offset, entry.data_len, new_data_off));
        }
    }

    for (kind, tok, old_span) in reader.o1_lookup().entries_sorted() {
        let mut new_offset = old_span.file_offset;
        for &(old_base, old_len, new_base) in &tensor_offset_remap {
            if old_span.file_offset >= old_base
                && old_span.file_offset.saturating_add(old_span.byte_len)
                    <= old_base.saturating_add(old_len)
            {
                new_offset = new_base + (old_span.file_offset - old_base);
                break;
            }
        }
        writer.o1_lookup_mut().insert(
            kind,
            tok,
            O1LookupSpan {
                file_offset: new_offset,
                byte_len: old_span.byte_len,
            },
        );
    }

    // 2. Reorder experts per layer by (hit_count DESC, expert_id ASC) and stream raw blobs contiguously.
    let mut experts_reordered = 0usize;
    let layers_optimized = by_layer.len();
    for (layer_idx, mut list) in by_layer {
        list.sort_by(|(ea, _), (eb, _)| {
            let ha = heat_map.get(&(layer_idx, *ea)).copied().unwrap_or(0);
            let hb = heat_map.get(&(layer_idx, *eb)).copied().unwrap_or(0);
            hb.cmp(&ha).then_with(|| ea.cmp(eb))
        });

        for (rank, (expert_id, old_span)) in list.into_iter().enumerate() {
            let payload_bytes = old_span.payload_bytes();
            let aligned_len = align_up(payload_bytes, PRISM_STORAGE_ALIGN_BYTES as u64);
            let new_offset = writer.write_aligned_blob_section(aligned_len, |dst| {
                stream_copy_range_with_hash(
                    &mut src_file,
                    old_span.file_offset,
                    payload_bytes,
                    dst,
                    &mut copy_buf,
                    &mut hasher,
                )?;
                let pad = aligned_len - payload_bytes;
                write_zero_padding(dst, pad)?;
                Ok(())
            })?;
            writer.expert_layout_mut().insert(
                layer_idx,
                expert_id,
                ExpertBlobSpan {
                    file_offset: new_offset,
                    byte_len: aligned_len,
                    ggml_type: old_span.ggml_type,
                    gate_bytes: old_span.gate_bytes,
                    up_bytes: old_span.up_bytes,
                    down_bytes: old_span.down_bytes,
                    heat_rank: rank as u32,
                    gate_ggml_type: old_span.gate_ggml_type,
                    up_ggml_type: old_span.up_ggml_type,
                    down_ggml_type: old_span.down_ggml_type,
                },
            );
            experts_reordered += 1;
        }
    }

    meta.source_sha256 = hex_encode(&hasher.finalize());
    writer.finish(&meta)?;

    let total_file_bytes = std::fs::metadata(out_prism).map_or(0, |m| m.len());
    Ok(PrismV3OptimizeReport {
        source_path: src_prism.to_path_buf(),
        output_path: out_prism.to_path_buf(),
        format_version: PRISM_FORMAT_VERSION,
        layers_optimized,
        experts_reordered,
        heat_records_loaded: heat_records.len(),
        total_file_bytes,
    })
}

/// Convenience builder for writing a `.prism v3` container with explicit tensor items,
/// `ExpertLayoutTable` blobs, and `O1LookupTable` entries (useful for PLE/Engram and tests).
pub struct PrismV3ExpertBlobInput<'a> {
    pub layer_idx: u16,
    pub expert_id: u16,
    pub ggml_type: u32,
    pub gate_bytes: &'a [u8],
    pub up_bytes: &'a [u8],
    pub down_bytes: &'a [u8],
    pub heat_rank: u32,
}

/// Writes a `.prism v3` container with optional standard tensors, `16KB`-aligned expert blobs,
/// and optional `(O1TableKind, token_id)` row mappings into an existing 2D tensor.
pub fn write_prism_v3_with_experts(
    path: &Path,
    items: &[super::PrismWriteTensor<'_>],
    experts: &[PrismV3ExpertBlobInput<'_>],
    o1_bindings: &[(O1TableKind, String)],
) -> Result<prism_protocol::PrismArtifactMetaJson, InferError> {
    let names: Vec<String> = items.iter().map(|i| i.name().to_owned()).collect();
    let mut hasher = Sha256::new();
    hasher.update(b"prism.write_v3.source\0");
    for exp in experts {
        hasher.update(exp.layer_idx.to_le_bytes());
        hasher.update(exp.expert_id.to_le_bytes());
        hasher.update(exp.gate_bytes);
        hasher.update(exp.up_bytes);
        hasher.update(exp.down_bytes);
    }
    let mut meta = build_artifact_meta(
        None,
        hex_encode(&hasher.finalize()),
        super::infer_items_quant_scheme(items),
        items.len(),
    );
    meta.format_version = PRISM_FORMAT_VERSION;
    let mut writer = StreamingPrismWriter::begin(path, &names, &meta, true)?;

    let mut tensor_spans: HashMap<String, (u64, u64, usize, usize)> = HashMap::new();
    for (idx, item) in items.iter().enumerate() {
        let (off, len, rows, elem_b) = writer.write_item_returning_span(idx, item)?;
        tensor_spans.insert(item.name().to_owned(), (off, len, rows, elem_b));
    }

    for (kind, tensor_name) in o1_bindings {
        if let Some(&(data_off, data_len, rows, _)) = tensor_spans.get(tensor_name)
            && rows > 0
        {
            let row_bytes = data_len / (rows as u64);
            for tok in 0..rows {
                if let Ok(tok_u32) = u32::try_from(tok) {
                    writer.o1_lookup_mut().insert(
                        *kind,
                        tok_u32,
                        O1LookupSpan {
                            file_offset: data_off + (tok as u64) * row_bytes,
                            byte_len: row_bytes,
                        },
                    );
                }
            }
        }
    }

    for exp in experts {
        let gate_len = exp.gate_bytes.len() as u64;
        let up_len = exp.up_bytes.len() as u64;
        let down_len = exp.down_bytes.len() as u64;
        let total = gate_len + up_len + down_len;
        if total == 0 {
            continue;
        }
        let aligned_len = align_up(total, PRISM_PAGE_ALIGN as u64);
        let file_offset = writer.write_aligned_blob_section(aligned_len, |dst| {
            dst.write_all(exp.gate_bytes)?;
            dst.write_all(exp.up_bytes)?;
            dst.write_all(exp.down_bytes)?;
            write_zero_padding(dst, aligned_len - total)?;
            Ok(())
        })?;
        writer.expert_layout_mut().insert(
            exp.layer_idx,
            exp.expert_id,
            ExpertBlobSpan {
                file_offset,
                byte_len: aligned_len,
                ggml_type: exp.ggml_type,
                gate_bytes: gate_len,
                up_bytes: up_len,
                down_bytes: down_len,
                heat_rank: exp.heat_rank,
                gate_ggml_type: if gate_len > 0 { exp.ggml_type } else { 0 },
                up_ggml_type: if up_len > 0 { exp.ggml_type } else { 0 },
                down_ggml_type: if down_len > 0 { exp.ggml_type } else { 0 },
            },
        );
    }

    writer.finish(&meta)?;
    Ok(meta)
}

fn write_zero_padding(dst: &mut dyn Write, mut pad: u64) -> Result<(), InferError> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while pad > 0 {
        let chunk = usize::try_from(pad).unwrap_or(ZEROS.len()).min(ZEROS.len());
        dst.write_all(&ZEROS[..chunk])?;
        pad -= chunk as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;

    use prism_hal::{
        AlignedIoBuffer, AsyncStorageEngine, IoPriority, PRISM_STORAGE_ALIGN_BYTES,
        PrioritizedDirectReadItem,
    };
    use prism_protocol::{PRISM_ENGINE_VERSION, PrismArtifactMetaJson};

    use super::*;
    use crate::loader::prism_pack::{PRISM_FORMAT_VERSION_V2, PRISM_MAGIC, PrismWriteTensor, align_up};

    fn write_synthetic_v2_file(
        path: &Path,
        tensor_name: &str,
        shape: &[usize],
        f32_data: &[f32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let meta = PrismArtifactMetaJson {
            engine_version: PRISM_ENGINE_VERSION.to_owned(),
            format_version: PRISM_FORMAT_VERSION_V2,
            hal_abi_version: 200,
            weight_layout_ver: 2,
            hal_arch_tag: "cpu".to_owned(),
            source_sha256: "v2_compat_test".to_owned(),
            quant_scheme: "float".to_owned(),
            tensor_count: 1,
            created_at_unix_ms: 1_700_000_000_000,
        };
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        let name_bytes = tensor_name.as_bytes();
        let desc_offset = 64u64;
        let names_offset = desc_offset + 128;
        let meta_offset = names_offset + (name_bytes.len() as u64);
        let data_offset = align_up(meta_offset + (meta_bytes.len() as u64) + 64, PRISM_PAGE_ALIGN as u64);
        let data_len = (f32_data.len() * 4) as u64;

        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(PRISM_MAGIC);
        hdr[4..8].copy_from_slice(&PRISM_FORMAT_VERSION_V2.to_le_bytes());
        hdr[8..12].copy_from_slice(&200u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&2u32.to_le_bytes());
        hdr[16..20].copy_from_slice(&1u32.to_le_bytes());
        hdr[20..24].copy_from_slice(&(PRISM_PAGE_ALIGN as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&desc_offset.to_le_bytes());
        hdr[32..40].copy_from_slice(&names_offset.to_le_bytes());
        hdr[40..48].copy_from_slice(&(name_bytes.len() as u64).to_le_bytes());
        hdr[48..56].copy_from_slice(&meta_offset.to_le_bytes());
        hdr[56..64].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());

        let mut desc = [0u8; 128];
        let hash = super::super::fnv1a_64(name_bytes);
        desc[0..8].copy_from_slice(&hash.to_le_bytes());
        desc[8..12].copy_from_slice(&0u32.to_le_bytes());
        desc[12..16].copy_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        desc[16..20].copy_from_slice(&0u32.to_le_bytes()); // F32
        desc[20..24].copy_from_slice(&(shape.len() as u32).to_le_bytes());
        for (i, &d) in shape.iter().enumerate() {
            desc[24 + i * 8..32 + i * 8].copy_from_slice(&(d as u64).to_le_bytes());
        }
        desc[64..72].copy_from_slice(&data_offset.to_le_bytes());
        desc[72..80].copy_from_slice(&data_len.to_le_bytes());

        let mut f = File::create(path)?;
        f.write_all(&hdr)?;
        f.write_all(&desc)?;
        f.write_all(name_bytes)?;
        f.write_all(&meta_bytes)?;
        let cur = meta_offset + (meta_bytes.len() as u64);
        let pad = (data_offset - cur) as usize;
        f.write_all(&vec![0u8; pad])?;
        for &v in f32_data {
            f.write_all(&v.to_le_bytes())?;
        }
        f.sync_all()?;
        Ok(())
    }

    #[test]
    fn prism_v3_reads_v2_backward_compat_and_direct_io_reads_16kb_expert_and_o1_table()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;

        // 1. Strict backward compatibility: PrismReader::open reads legacy .prism v2 seamlessly.
        let v2_path = tmp.path().join("legacy_v2.prism");
        let v2_weights = vec![1.25f32, -2.5, 3.75, 4.0];
        write_synthetic_v2_file(&v2_path, "model.norm.weight", &[4], &v2_weights)?;
        let r2 = PrismReader::open(&v2_path)?;
        assert_eq!(r2.format_version(), 2);
        assert_eq!(r2.metadata().format_version, 2);
        assert!(r2.expert_layout().is_empty());
        assert!(r2.o1_lookup().is_empty());
        let (shape2, got2) = r2.read_f32("model.norm.weight")?;
        assert_eq!(shape2, vec![4]);
        assert_eq!(got2, v2_weights);

        // 2. Write .prism v3 with PLE O1LookupTable + 16KB-aligned ExpertLayoutTable blobs
        // and verify real AsyncStorageEngine Direct-IO read!
        let v3_path = tmp.path().join("model_v3.prism");
        let ple_rows = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [3, 2]
        let gate_e0: Vec<u8> = (0..144).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
        let up_e0: Vec<u8> = (0..144).map(|i| ((i * 11 + 3) & 0xFF) as u8).collect();
        let down_e0: Vec<u8> = (0..210).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        let gate_e1: Vec<u8> = (0..144).map(|i| ((i * 3 + 9) & 0xFF) as u8).collect();
        let up_e1: Vec<u8> = (0..144).map(|i| ((i * 5 + 17) & 0xFF) as u8).collect();
        let down_e1: Vec<u8> = (0..210).map(|i| ((i * 19 + 23) & 0xFF) as u8).collect();

        let meta3 = write_prism_v3_with_experts(
            &v3_path,
            &[PrismWriteTensor::F32 {
                name: "model.embed_tokens_per_layer.weight".to_owned(),
                shape: vec![3, 2],
                data: &ple_rows,
            }],
            &[
                PrismV3ExpertBlobInput {
                    layer_idx: 0,
                    expert_id: 0,
                    ggml_type: 12, // Q4_K
                    gate_bytes: &gate_e0,
                    up_bytes: &up_e0,
                    down_bytes: &down_e0,
                    heat_rank: 0,
                },
                PrismV3ExpertBlobInput {
                    layer_idx: 0,
                    expert_id: 1,
                    ggml_type: 12,
                    gate_bytes: &gate_e1,
                    up_bytes: &up_e1,
                    down_bytes: &down_e1,
                    heat_rank: 1,
                },
            ],
            &[(
                O1TableKind::Ple,
                "model.embed_tokens_per_layer.weight".to_owned(),
            )],
        )?;
        assert_eq!(meta3.format_version, 3);

        let r3 = PrismReader::open(&v3_path)?;
        assert_eq!(r3.format_version(), 3);
        assert_eq!(r3.expert_layout().len(), 2);
        assert_eq!(r3.o1_lookup().len(), 3);

        // Verify deterministic O(1) lookup for PLE token_id = 1
        let tok1_span = r3
            .o1_lookup()
            .get(O1TableKind::Ple, 1)
            .ok_or("missing PLE O(1) span for token 1")?;
        assert_eq!(tok1_span.byte_len, 8);
        let raw_tok1 = &r3.mmap().as_slice()
            [tok1_span.file_offset as usize..(tok1_span.file_offset + tok1_span.byte_len) as usize];
        assert_eq!(
            f32::from_le_bytes([raw_tok1[0], raw_tok1[1], raw_tok1[2], raw_tok1[3]]),
            3.0
        );
        assert_eq!(
            f32::from_le_bytes([raw_tok1[4], raw_tok1[5], raw_tok1[6], raw_tok1[7]]),
            4.0
        );

        // Verify 16KB alignment and real AsyncStorageEngine Direct-IO read of expert (0, 1)
        let span1 = r3
            .expert_layout()
            .get(0, 1)
            .ok_or("missing expert (0, 1)")?;
        assert_eq!(span1.file_offset % (PRISM_STORAGE_ALIGN_BYTES as u64), 0);
        assert_eq!(span1.byte_len % (PRISM_STORAGE_ALIGN_BYTES as u64), 0);
        assert_eq!(span1.byte_len, PRISM_STORAGE_ALIGN_BYTES as u64);

        let engine = AsyncStorageEngine::new()?;
        let direct_file = engine.open_direct(&v3_path)?;
        let mut io_buf = AlignedIoBuffer::new(span1.byte_len as usize)?;
        let mut items = [PrioritizedDirectReadItem {
            file: &direct_file,
            file_offset: span1.file_offset,
            dst: io_buf.as_mut_slice(),
            user_tag: 101,
            priority: IoPriority::DueParked,
        }];
        let outcomes = engine.read_batch_direct_prioritized(&mut items)?;
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].bytes_read, span1.byte_len as usize);
        assert!(engine.stats().physical_bytes_read >= span1.byte_len);

        let g_len = span1.gate_bytes as usize;
        let u_len = span1.up_bytes as usize;
        let d_len = span1.down_bytes as usize;
        assert_eq!(&io_buf[..g_len], gate_e1.as_slice());
        assert_eq!(&io_buf[g_len..g_len + u_len], up_e1.as_slice());
        assert_eq!(&io_buf[g_len + u_len..g_len + u_len + d_len], down_e1.as_slice());
        Ok(())
    }

    #[test]
    fn optimize_prism_v3_layout_reorders_experts_by_heat_and_remaps_o1_table()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let src_v3 = tmp.path().join("src_v3.prism");
        let ple_rows = vec![0.0f32, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]; // [4, 2]
        let make_blob = |layer: u16, eid: u16, kind_idx: u8| -> Vec<u8> {
            (0..34)
                .map(|i| ((layer as usize * 73 + eid as usize * 31 + kind_idx as usize * 17 + i) & 0xFF) as u8)
                .collect()
        };

        let mut raw_specs = Vec::new();
        for layer in 0..2u16 {
            for eid in 0..3u16 {
                raw_specs.push((
                    layer,
                    eid,
                    make_blob(layer, eid, 0),
                    make_blob(layer, eid, 1),
                    make_blob(layer, eid, 2),
                ));
            }
        }
        let inputs: Vec<PrismV3ExpertBlobInput<'_>> = raw_specs
            .iter()
            .map(|(layer, eid, g, u, d)| PrismV3ExpertBlobInput {
                layer_idx: *layer,
                expert_id: *eid,
                ggml_type: 12, // Q4_K
                gate_bytes: g,
                up_bytes: u,
                down_bytes: d,
                heat_rank: u32::from(*eid),
            })
            .collect();

        let meta = write_prism_v3_with_experts(
            &src_v3,
            &[PrismWriteTensor::F32 {
                name: "model.embed_tokens_per_layer.weight".to_owned(),
                shape: vec![4, 2],
                data: &ple_rows,
            }],
            &inputs,
            &[(
                O1TableKind::Ple,
                "model.embed_tokens_per_layer.weight".to_owned(),
            )],
        )?;
        assert_eq!(meta.format_version, 3);

        let reader = PrismReader::open(&src_v3)?;
        assert_eq!(reader.expert_layout().len(), 6);
        assert_eq!(reader.o1_lookup().len(), 4);

        // Write expert_heat.bin making expert 2 hottest on layer 0, and expert 1 hottest on layer 1.
        let heat_path = tmp.path().join("expert_heat.bin");
        write_expert_heat_file(
            &heat_path,
            &[
                ExpertHeatRecord { layer_idx: 0, expert_id: 2, hit_count: 500 },
                ExpertHeatRecord { layer_idx: 0, expert_id: 0, hit_count: 10 },
                ExpertHeatRecord { layer_idx: 0, expert_id: 1, hit_count: 120 },
                ExpertHeatRecord { layer_idx: 1, expert_id: 1, hit_count: 900 },
                ExpertHeatRecord { layer_idx: 1, expert_id: 2, hit_count: 40 },
            ],
        )?;
        let opt_v3 = tmp.path().join("optimized.prism");
        let opt_rep = optimize_prism_v3_layout(&src_v3, &heat_path, &opt_v3)?;
        assert_eq!(opt_rep.format_version, 3);
        assert_eq!(opt_rep.layers_optimized, 2);
        assert_eq!(opt_rep.experts_reordered, 6);

        let opt_reader = PrismReader::open(&opt_v3)?;
        let l0_order: Vec<u16> = opt_reader
            .expert_layout()
            .layer_experts_by_offset(0)
            .into_iter()
            .map(|(eid, _)| eid)
            .collect();
        assert_eq!(l0_order, vec![2, 1, 0]);
        let l1_order: Vec<u16> = opt_reader
            .expert_layout()
            .layer_experts_by_offset(1)
            .into_iter()
            .map(|(eid, _)| eid)
            .collect();
        assert_eq!(l1_order, vec![1, 2, 0]);

        // Verify hot expert 2 on layer 0 has heat_rank == 0 and bit-identical bytes + 16KB alignment
        let s02 = opt_reader
            .expert_layout()
            .get(0, 2)
            .ok_or("missing optimized (0, 2)")?;
        assert_eq!(s02.heat_rank, 0);
        assert_eq!(s02.file_offset % (PRISM_STORAGE_ALIGN_BYTES as u64), 0);
        assert_eq!(s02.byte_len % (PRISM_STORAGE_ALIGN_BYTES as u64), 0);
        assert_eq!(
            opt_reader.expert_blob_bytes(0, 2),
            reader.expert_blob_bytes(0, 2)
        );
        // Verify O(1) PLE lookup still resolves valid remapped row 2
        let ple2 = opt_reader
            .o1_lookup()
            .get(O1TableKind::Ple, 2)
            .ok_or("missing remapped PLE O(1) entry")?;
        assert_eq!(ple2.byte_len, 8);
        let raw_tok2 = &opt_reader.mmap().as_slice()
            [ple2.file_offset as usize..(ple2.file_offset + ple2.byte_len) as usize];
        assert_eq!(
            f32::from_le_bytes([raw_tok2[0], raw_tok2[1], raw_tok2[2], raw_tok2[3]]),
            2.0
        );
        Ok(())
    }
}

