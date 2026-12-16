//! `.prism` v2/v3 (`16KB` page-aligned zero-copy weight container with embedded
//! `PrismArtifactMetaJson` version JSON, streaming `< 512MB` RSS packer, cross-process
//! advisory `FileLockGuard`, atomic write-fsync-rename, `manifest.json` LRU cache,
//! `ExpertLayoutTable`, and `O1LookupTable` for Safetensors checkpoints).

mod streaming;
pub mod v3;

pub use streaming::{
    STREAMING_QUANT_CHUNK_BUDGET_BYTES, STREAMING_QUANT_MAX_CHUNK_ROWS,
    streaming_quant_chunk_rows,
};
pub use v3::{
    ExpertBlobSpan, ExpertHeatRecord, ExpertLayoutEntry, ExpertLayoutTable, O1LookupSpan,
    O1LookupTable, O1TableKind, PrismV3ExpertBlobInput, PrismV3OptimizeReport,
    V3_STREAM_COPY_BUFFER_BYTES, optimize_prism_v3_layout, read_expert_heat_file,
    write_expert_heat_file, write_prism_v3_with_experts,
};

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use half::{bf16, f16};
use prism_hal::{FileLockGuard, HalDevice, ReadOnlyMmap};
use prism_protocol::{
    PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION, PrismArtifactMetaJson, QuantizationMode,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::InferError;
use crate::loader::safetensors::{SafeDtype, SafeTensorsStore};

/// 4-byte binary magic for `.prism` v2/v3 containers.
pub const PRISM_MAGIC: &[u8; 4] = b"PRSM";
/// Legacy `.prism v2` format version supported for backward-compatible reads.
pub const PRISM_FORMAT_VERSION_V2: u32 = 2;
/// `16KB` (`16384B`) section alignment satisfying Apple Silicon 16KB VM pages
/// (`newBufferWithBytesNoCopy:`) and x86_64/Windows 4KB pages.
pub const PRISM_PAGE_ALIGN: usize = 16_384;
pub const DEFAULT_WHT_BLOCK_SIZE: usize = 128;
pub const DEFAULT_GROUP_SIZE: usize = 64;

const HEADER_BYTES: usize = 64;
const DESCRIPTOR_BYTES: usize = 128;
const MAX_META_JSON_BYTES: u64 = 16 * 1024 * 1024;
const MAX_NAMES_BYTES: u64 = 64 * 1024 * 1024;

static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Computes the largest power-of-two Hadamard block size (`<= max_block`, down to `32`)
/// dividing `in_dim`; returns `1` (no rotation) when indivisible.
pub const fn adaptive_hadamard_block(in_dim: usize, max_block: usize) -> usize {
    let mut b = if max_block >= 128 {
        128
    } else if max_block >= 64 {
        64
    } else if max_block >= 32 {
        32
    } else {
        1
    };
    while b >= 32 {
        if in_dim.is_multiple_of(b) {
            return b;
        }
        b >>= 1;
    }
    1
}

/// Binary tensor storage encoding inside `.prism`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrismTensorEncoding {
    F32,
    F16,
    Bf16,
    I64,
    W8Hadamard,
    W4Hadamard,
}

impl PrismTensorEncoding {
    const fn to_code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Bf16 => 2,
            Self::I64 => 3,
            Self::W8Hadamard => 4,
            Self::W4Hadamard => 5,
        }
    }

    fn from_code(code: u32) -> Result<Self, InferError> {
        match code {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Bf16),
            3 => Ok(Self::I64),
            4 => Ok(Self::W8Hadamard),
            5 => Ok(Self::W4Hadamard),
            other => Err(InferError::InvalidArtifact(format!(
                "unsupported .prism tensor encoding code {other}"
            ))),
        }
    }

    pub const fn float_elem_bytes(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::Bf16 => Some(2),
            Self::I64 | Self::W8Hadamard | Self::W4Hadamard => None,
        }
    }
}

/// Optional zero-copy `16KB`-aligned `ReadOnlyMmap` backing span for UMA GPU registration.
#[derive(Debug, Clone)]
pub struct PrismMmapSpan {
    pub mmap: Arc<ReadOnlyMmap>,
    pub data_offset: usize,
    pub data_len: usize,
    pub scales_offset: usize,
    pub scales_len: usize,
}

/// Parsed tensor descriptor entry inside a `.prism` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrismTensorEntry {
    pub name: String,
    pub name_hash: u64,
    pub shape: Vec<usize>,
    pub encoding: PrismTensorEncoding,
    pub group_size: usize,
    pub wht_block_size: usize,
    pub data_offset: u64,
    pub data_len: u64,
    pub scales_offset: u64,
    pub scales_len: u64,
    #[serde(default)]
    pub raw_ggml_type: Option<u32>,
}

/// Quantized 2D matrix in `.prism` W8 Hadamard format.
#[derive(Debug, Clone)]
pub struct QuantizedW8Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
    pub wht_block_size: usize,
    pub weights_q8: Vec<i8>,
    pub scales: Vec<f32>,
    pub mmap_span: Option<Box<PrismMmapSpan>>,
}

/// Quantized 2D matrix in `.prism` W4 Hadamard format (2 signed int4 nibbles/byte, bias +8).
#[derive(Debug, Clone)]
pub struct QuantizedW4Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
    pub wht_block_size: usize,
    pub weights_q4_packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub mmap_span: Option<Box<PrismMmapSpan>>,
}

/// Cache directory `manifest.json` entry tracking `.prism` version metadata and LRU timestamps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrismManifestEntry {
    pub file_name: String,
    pub file_bytes: u64,
    pub last_accessed_unix_ms: u64,
    pub artifact: PrismArtifactMetaJson,
}

/// Top-level `manifest.json` stored in `HardwareConfig::prism_cache_dir`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrismCacheManifest {
    pub engine_version: String,
    pub format_version: u32,
    pub entries: BTreeMap<String, PrismManifestEntry>,
}

impl Default for PrismCacheManifest {
    fn default() -> Self {
        Self {
            engine_version: PRISM_ENGINE_VERSION.to_owned(),
            format_version: PRISM_FORMAT_VERSION,
            entries: BTreeMap::new(),
        }
    }
}

/// Applies adaptive orthogonal Walsh-Hadamard rotation (`128 -> 64 -> 32 -> 1`) to each row
/// and quantizes into symmetric per-group INT8 (`[-127, 127]`).
pub fn quantize_matrix_w8_hadamard(
    device: &HalDevice,
    out_dim: usize,
    in_dim: usize,
    weights_f32: &[f32],
    group_size: usize,
    max_wht_block_size: usize,
) -> Result<QuantizedW8Matrix, InferError> {
    if group_size == 0 || weights_f32.len() != out_dim.saturating_mul(in_dim) {
        return Err(InferError::InvalidArtifact(
            "quantize_matrix_w8_hadamard shape mismatch".to_owned(),
        ));
    }
    let wht_block_size = adaptive_hadamard_block(in_dim, max_wht_block_size);
    let groups_per_row = in_dim.div_ceil(group_size);
    let mut weights_q8 = vec![0i8; out_dim * in_dim];
    let mut scales = vec![0.0f32; out_dim * groups_per_row];
    let mut row_buf = vec![0.0f32; in_dim];

    streaming::quantize_w8_rows_into(
        device,
        streaming::RowQuantParams {
            in_dim,
            group_size,
            wht_block_size,
        },
        weights_f32,
        &mut row_buf,
        &mut weights_q8,
        &mut scales,
    )?;

    Ok(QuantizedW8Matrix {
        out_dim,
        in_dim,
        group_size,
        wht_block_size,
        weights_q8,
        scales,
        mmap_span: None,
    })
}

/// Applies adaptive orthogonal Walsh-Hadamard rotation (`128 -> 64 -> 32 -> 1`) to each row
/// and quantizes into packed symmetric per-group INT4 (`[-7, 7]` stored as `q + 8` in `0..15`).
pub fn quantize_matrix_w4_hadamard(
    device: &HalDevice,
    out_dim: usize,
    in_dim: usize,
    weights_f32: &[f32],
    group_size: usize,
    max_wht_block_size: usize,
) -> Result<QuantizedW4Matrix, InferError> {
    if group_size == 0 || weights_f32.len() != out_dim.saturating_mul(in_dim) {
        return Err(InferError::InvalidArtifact(
            "quantize_matrix_w4_hadamard shape mismatch".to_owned(),
        ));
    }
    let wht_block_size = adaptive_hadamard_block(in_dim, max_wht_block_size);
    let packed_row_bytes = in_dim.div_ceil(2);
    let groups_per_row = in_dim.div_ceil(group_size);
    let mut weights_q4_packed = vec![0u8; out_dim * packed_row_bytes];
    let mut scales = vec![0.0f32; out_dim * groups_per_row];
    let mut row_buf = vec![0.0f32; in_dim];

    streaming::quantize_w4_rows_into(
        device,
        streaming::RowQuantParams {
            in_dim,
            group_size,
            wht_block_size,
        },
        weights_f32,
        &mut row_buf,
        &mut weights_q4_packed,
        &mut scales,
    )?;

    Ok(QuantizedW4Matrix {
        out_dim,
        in_dim,
        group_size,
        wht_block_size,
        weights_q4_packed,
        scales,
        mmap_span: None,
    })
}

pub enum PrismWriteTensor<'a> {
    F32 {
        name: String,
        shape: Vec<usize>,
        data: &'a [f32],
    },
    F16 {
        name: String,
        shape: Vec<usize>,
        raw_bytes: &'a [u8],
    },
    Bf16 {
        name: String,
        shape: Vec<usize>,
        raw_bytes: &'a [u8],
    },
    I64 {
        name: String,
        shape: Vec<usize>,
        data: &'a [i64],
    },
    W8Hadamard {
        name: String,
        mat: &'a QuantizedW8Matrix,
    },
    W4Hadamard {
        name: String,
        mat: &'a QuantizedW4Matrix,
    },
}

impl PrismWriteTensor<'_> {
    fn name(&self) -> &str {
        match self {
            Self::F32 { name, .. }
            | Self::F16 { name, .. }
            | Self::Bf16 { name, .. }
            | Self::I64 { name, .. }
            | Self::W8Hadamard { name, .. }
            | Self::W4Hadamard { name, .. } => name.as_str(),
        }
    }
}

/// Builds default `PrismArtifactMetaJson` populated with `PRISM_ENGINE_VERSION` and `PRISM_FORMAT_VERSION`.
pub fn build_artifact_meta(
    device: Option<&HalDevice>,
    source_sha256: String,
    quant_scheme: &str,
    tensor_count: usize,
) -> PrismArtifactMetaJson {
    let (hal_abi_version, weight_layout_ver, hal_arch_tag) = match device {
        Some(dev) => {
            let info = dev.info();
            (info.abi_version, info.weight_layout_ver, info.arch_tag.clone())
        }
        None => (200, 2, std::env::consts::ARCH.to_owned()),
    };
    PrismArtifactMetaJson {
        engine_version: PRISM_ENGINE_VERSION.to_owned(),
        format_version: PRISM_FORMAT_VERSION,
        hal_abi_version,
        weight_layout_ver,
        hal_arch_tag,
        source_sha256,
        quant_scheme: quant_scheme.to_owned(),
        tensor_count,
        created_at_unix_ms: now_unix_ms(),
    }
}

const CONTENT_FULL_HASH_THRESHOLD_BYTES: usize = 1024 * 1024;
const CONTENT_SAMPLE_BLOCK_BYTES: usize = 64 * 1024;

/// Writes in-memory tensors into a `16KB`-aligned `.prism` v2 container with embedded version JSON.
pub fn write_prism_v2(
    path: &Path,
    items: &[PrismWriteTensor<'_>],
) -> Result<PrismArtifactMetaJson, InferError> {
    let quant_scheme = infer_items_quant_scheme(items);
    let mut hasher = Sha256::new();
    hasher.update(b"prism.write_v2.source.v1\0");
    for item in items {
        hasher.update(item.name().as_bytes());
        hasher.update([0u8]);
        match item {
            PrismWriteTensor::F32 { shape, data, .. } => {
                hash_shape(&mut hasher, PrismTensorEncoding::F32, shape);
                hash_content_bytes(&mut hasher, bytemuck::cast_slice::<f32, u8>(data));
            }
            PrismWriteTensor::F16 {
                shape, raw_bytes, ..
            } => {
                hash_shape(&mut hasher, PrismTensorEncoding::F16, shape);
                hash_content_bytes(&mut hasher, raw_bytes);
            }
            PrismWriteTensor::Bf16 {
                shape, raw_bytes, ..
            } => {
                hash_shape(&mut hasher, PrismTensorEncoding::Bf16, shape);
                hash_content_bytes(&mut hasher, raw_bytes);
            }
            PrismWriteTensor::I64 { shape, data, .. } => {
                hash_shape(&mut hasher, PrismTensorEncoding::I64, shape);
                hash_content_bytes(&mut hasher, bytemuck::cast_slice::<i64, u8>(data));
            }
            PrismWriteTensor::W8Hadamard { mat, .. } => {
                hash_shape(
                    &mut hasher,
                    PrismTensorEncoding::W8Hadamard,
                    &[mat.out_dim, mat.in_dim],
                );
                hasher.update((mat.group_size as u64).to_le_bytes());
                hasher.update((mat.wht_block_size as u64).to_le_bytes());
                hash_content_bytes(&mut hasher, bytemuck::cast_slice::<i8, u8>(&mat.weights_q8));
                hash_content_bytes(&mut hasher, bytemuck::cast_slice::<f32, u8>(&mat.scales));
            }
            PrismWriteTensor::W4Hadamard { mat, .. } => {
                hash_shape(
                    &mut hasher,
                    PrismTensorEncoding::W4Hadamard,
                    &[mat.out_dim, mat.in_dim],
                );
                hasher.update((mat.group_size as u64).to_le_bytes());
                hasher.update((mat.wht_block_size as u64).to_le_bytes());
                hash_content_bytes(&mut hasher, &mat.weights_q4_packed);
                hash_content_bytes(&mut hasher, bytemuck::cast_slice::<f32, u8>(&mat.scales));
            }
        }
    }
    let source_sha256 = hex_encode(&hasher.finalize());
    let meta = build_artifact_meta(None, source_sha256, quant_scheme, items.len());
    write_prism_v2_with_meta(path, items, meta)
}

/// Writes in-memory tensors into a `16KB`-aligned `.prism` v2 container with explicit `PrismArtifactMetaJson`.
pub fn write_prism_v2_with_meta(
    path: &Path,
    items: &[PrismWriteTensor<'_>],
    mut meta: PrismArtifactMetaJson,
) -> Result<PrismArtifactMetaJson, InferError> {
    meta.engine_version = PRISM_ENGINE_VERSION.to_owned();
    meta.format_version = PRISM_FORMAT_VERSION;
    meta.tensor_count = items.len();
    meta.quant_scheme = infer_items_quant_scheme(items).to_owned();

    let names: Vec<String> = items.iter().map(|i| i.name().to_owned()).collect();
    let mut writer = StreamingPrismWriter::begin(path, &names, &meta, true)?;
    for (idx, item) in items.iter().enumerate() {
        match item {
            PrismWriteTensor::F32 { shape, data, .. } => {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                writer.write_single_section(idx, shape, PrismTensorEncoding::F32, &bytes)?;
            }
            PrismWriteTensor::F16 {
                shape, raw_bytes, ..
            } => {
                writer.write_single_section(idx, shape, PrismTensorEncoding::F16, raw_bytes)?;
            }
            PrismWriteTensor::Bf16 {
                shape, raw_bytes, ..
            } => {
                writer.write_single_section(idx, shape, PrismTensorEncoding::Bf16, raw_bytes)?;
            }
            PrismWriteTensor::I64 { shape, data, .. } => {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                writer.write_single_section(idx, shape, PrismTensorEncoding::I64, &bytes)?;
            }
            PrismWriteTensor::W8Hadamard { mat, .. } => {
                let q_bytes = bytemuck::cast_slice::<i8, u8>(&mat.weights_q8);
                let s_bytes: Vec<u8> = mat.scales.iter().flat_map(|v| v.to_le_bytes()).collect();
                writer.write_quantized_sections(QuantizedSectionSpec {
                    idx,
                    shape: &[mat.out_dim, mat.in_dim],
                    encoding: PrismTensorEncoding::W8Hadamard,
                    group_size: mat.group_size,
                    wht_block_size: mat.wht_block_size,
                    q_bytes,
                    s_bytes: &s_bytes,
                })?;
            }
            PrismWriteTensor::W4Hadamard { mat, .. } => {
                let s_bytes: Vec<u8> = mat.scales.iter().flat_map(|v| v.to_le_bytes()).collect();
                writer.write_quantized_sections(QuantizedSectionSpec {
                    idx,
                    shape: &[mat.out_dim, mat.in_dim],
                    encoding: PrismTensorEncoding::W4Hadamard,
                    group_size: mat.group_size,
                    wht_block_size: mat.wht_block_size,
                    q_bytes: &mat.weights_q4_packed,
                    s_bytes: &s_bytes,
                })?;
            }
        }
    }
    writer.finish(&meta)?;
    Ok(meta)
}

/// Streams an entire HuggingFace / Safetensors checkpoint directory into a `16KB`-aligned
/// `.prism` container one tensor at a time (`< 512MB` peak RSS via `MADV_DONTNEED`) and embeds
/// `PrismArtifactMetaJson` (`engine_version`, `format_version`, `source_sha256`, `quant_scheme`).
///
/// Strictly rejects GGUF checkpoints: GGUF files are already pre-quantized and must be served
/// directly without packing to `.prism`.
pub fn pack_model_dir_to_prism(
    device: &HalDevice,
    model_dir: &Path,
    out_path: &Path,
    quant: QuantizationMode,
) -> Result<PrismArtifactMetaJson, InferError> {
    if crate::loader::gguf::is_gguf_checkpoint_path(model_dir) {
        return Err(InferError::InvalidArtifact(
            "GGUF checkpoints are already pre-quantized and must be served directly without packing to .prism; .prism is reserved exclusively for Safetensors checkpoints".to_owned(),
        ));
    }
    if quant == QuantizationMode::GgufNative {
        return Err(InferError::InvalidArtifact(
            "QuantizationMode::GgufNative is for direct GGUF execution and cannot be packed into .prism".to_owned(),
        ));
    }
    pack_model_dir_to_prism_inner(device, model_dir, out_path, quant, true)
}

fn pack_model_dir_to_prism_inner(
    device: &HalDevice,
    model_dir: &Path,
    out_path: &Path,
    quant: QuantizationMode,
    acquire_lock: bool,
) -> Result<PrismArtifactMetaJson, InferError> {
    if crate::loader::gguf::is_gguf_checkpoint_path(model_dir) {
        return Err(InferError::InvalidArtifact(
            "GGUF checkpoints are already pre-quantized and must be served directly without packing to .prism; .prism is reserved exclusively for Safetensors checkpoints".to_owned(),
        ));
    }
    if quant == QuantizationMode::GgufNative {
        return Err(InferError::InvalidArtifact(
            "QuantizationMode::GgufNative is for direct GGUF execution and cannot be packed into .prism".to_owned(),
        ));
    }
    let store = SafeTensorsStore::open_dir(model_dir)?;
    let tensor_names = store.primary_tensor_names();
    if tensor_names.is_empty() {
        return Err(InferError::InvalidArtifact(format!(
            "no tensors found in {} to pack into .prism",
            model_dir.display()
        )));
    }
    let source_sha256 = compute_source_fingerprint(model_dir, &store, &tensor_names)?;
    let initial_scheme = expected_prism_pack_scheme(quant);
    let mut meta = build_artifact_meta(Some(device), source_sha256, initial_scheme, tensor_names.len());

    let mut writer = StreamingPrismWriter::begin(out_path, &tensor_names, &meta, acquire_lock)?;
    let mut wrote_w4 = false;
    let mut wrote_w8 = false;
    for (idx, name) in tensor_names.iter().enumerate() {
        let tmeta = store
            .meta(name)
            .cloned()
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;

        let is_packed_fp4 = tmeta.dtype == SafeDtype::U8
            && store.find_companion_scale_key(name).is_some();
        match tmeta.dtype {
            SafeDtype::I64 | SafeDtype::I32 => {
                let (shape, vals) = store.read_i64(name)?;
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                writer.write_single_section(idx, &shape, PrismTensorEncoding::I64, &bytes)?;
            }
            SafeDtype::U8 if !is_packed_fp4 => {
                let (shape, vals) = store.read_f32(name)?;
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                writer.write_single_section(idx, &shape, PrismTensorEncoding::F32, &bytes)?;
            }
            SafeDtype::U32 | SafeDtype::Bool | SafeDtype::I8 | SafeDtype::U16 | SafeDtype::I16 => {
                // Skip non-weight auxiliary masks or store empty zero-len F32 placeholder if shape is 0;
                // primary_tensor_names() already filters auxiliary scale_inv & non-numeric metadata.
                let (shape, vals) = store.read_f32(name)?;
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                writer.write_single_section(idx, &shape, PrismTensorEncoding::F32, &bytes)?;
            }
            SafeDtype::F32
            | SafeDtype::F16
            | SafeDtype::BF16
            | SafeDtype::F8E4M3
            | SafeDtype::F8E8M0
            | SafeDtype::F64
            | SafeDtype::U8 => {
                let logical_shape = if is_packed_fp4 {
                    let mut s = tmeta.shape.clone();
                    if let Some(last) = s.last_mut() {
                        *last = last.saturating_mul(2);
                    }
                    s
                } else {
                    tmeta.shape.clone()
                };
                if should_quantize_2d_linear(name, &logical_shape, quant) {
                    match streaming::stream_quantize_2d_linear_to_writer(
                        idx,
                        name,
                        &logical_shape,
                        quant,
                        device,
                        &store,
                        &mut writer,
                    )? {
                        PrismTensorEncoding::W4Hadamard => wrote_w4 = true,
                        PrismTensorEncoding::W8Hadamard => wrote_w8 = true,
                        _ => {}
                    }
                } else if let Some((enc, raw_bytes)) = store.raw_half_bytes(name) {
                    // Preserve native F16/BF16 bytes for huge embeddings / 3D MoE tensors with zero 2x F32 bloat.
                    writer.write_single_section(idx, &tmeta.shape, enc, raw_bytes)?;
                } else {
                    streaming::stream_float_tensor_to_writer(
                        idx,
                        name,
                        &logical_shape,
                        &store,
                        &mut writer,
                    )?;
                }
            }
        }
        store.advise_dontneed_tensor(name);
    }
    meta.quant_scheme = if wrote_w4 {
        "w4_hadamard".to_owned()
    } else if wrote_w8 {
        "w8_hadamard".to_owned()
    } else {
        "float".to_owned()
    };
    writer.finish(&meta)?;
    Ok(meta)
}

/// Resolves or atomically packs a cached `.prism` artifact inside `cache_dir`, updating `manifest.json`
/// (including `engine_version` and `format_version`) and enforcing `max_disk_gb` LRU eviction.
pub fn ensure_or_pack_prism_cache(
    device: &HalDevice,
    model_dir: &Path,
    cache_dir: &Path,
    max_disk_gb: u64,
    quant: QuantizationMode,
) -> Result<(PathBuf, PrismArtifactMetaJson), InferError> {
    if crate::loader::gguf::is_gguf_checkpoint_path(model_dir) {
        return Err(InferError::InvalidArtifact(
            "GGUF checkpoints are already pre-quantized and must be served directly without packing to .prism; .prism is reserved exclusively for Safetensors checkpoints".to_owned(),
        ));
    }
    if quant == QuantizationMode::GgufNative {
        return Err(InferError::InvalidArtifact(
            "QuantizationMode::GgufNative is for direct GGUF execution and cannot be packed into .prism".to_owned(),
        ));
    }
    std::fs::create_dir_all(cache_dir)?;
    let store = SafeTensorsStore::open_dir(model_dir)?;
    let tensor_names = store.primary_tensor_names();
    let source_sha256 = compute_source_fingerprint(model_dir, &store, &tensor_names)?;
    let expected_pack_scheme = expected_prism_pack_scheme(quant);
    let cache_key = format!(
        "{}_{}_{}_v{}",
        &source_sha256[..16],
        expected_pack_scheme,
        device.info().arch_tag.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
        PRISM_FORMAT_VERSION
    );
    let prism_path = cache_dir.join(format!("{cache_key}.prism"));
    let lock_path = cache_dir.join(format!("{cache_key}.prism.lock"));
    let _guard = FileLockGuard::acquire(&lock_path)?;

    if prism_path.is_file()
        && let Ok(reader) = PrismReader::open(&prism_path)
    {
        let meta = reader.metadata().clone();
        if meta.format_version == PRISM_FORMAT_VERSION
            && meta.source_sha256 == source_sha256
            && (meta.quant_scheme == expected_pack_scheme || meta.quant_scheme == "float")
        {
            update_cache_manifest(cache_dir, &cache_key, &prism_path, &meta)?;
            return Ok((prism_path, meta));
        }
    }

    drop(store);
    let meta = pack_model_dir_to_prism_inner(device, model_dir, &prism_path, quant, false)?;
    update_cache_manifest(cache_dir, &cache_key, &prism_path, &meta)?;
    if max_disk_gb > 0 {
        let max_bytes = max_disk_gb.saturating_mul(1024 * 1024 * 1024);
        let _ = evict_prism_cache_lru_except(cache_dir, max_bytes, Some(&prism_path))?;
    }
    Ok((prism_path, meta))
}

/// Evicts oldest `.prism` files in `cache_dir` until total disk usage is `<= max_disk_bytes`.
pub fn evict_prism_cache_lru(cache_dir: &Path, max_disk_bytes: u64) -> Result<usize, InferError> {
    evict_prism_cache_lru_except(cache_dir, max_disk_bytes, None)
}

fn evict_prism_cache_lru_except(
    cache_dir: &Path,
    max_disk_bytes: u64,
    keep_path: Option<&Path>,
) -> Result<usize, InferError> {
    if !cache_dir.is_dir() || max_disk_bytes == 0 {
        return Ok(0);
    }
    let manifest_path = cache_dir.join("manifest.json");
    let mut manifest = read_cache_manifest(&manifest_path);

    let mut files: Vec<(PathBuf, u64, u64)> = Vec::new();
    let mut total_bytes = 0u64;
    for entry in std::fs::read_dir(cache_dir)? {
        let entry = entry?;
        let path = entry.path();
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if fname.starts_with('.') || path.extension().and_then(|s| s.to_str()) != Some("prism") {
            continue;
        }
        let meta = entry.metadata()?;
        let len = meta.len();
        let mtime_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        let last_access = manifest
            .entries
            .values()
            .find(|e| e.file_name == fname)
            .map_or(mtime_ms, |e| e.last_accessed_unix_ms);
        total_bytes = total_bytes.saturating_add(len);
        files.push((path, len, last_access));
    }
    if total_bytes <= max_disk_bytes {
        return Ok(0);
    }
    files.sort_by_key(|(_, _, ts)| *ts);
    let mut evicted = 0usize;
    for (path, len, _) in files {
        if total_bytes <= max_disk_bytes {
            break;
        }
        if keep_path.is_some_and(|kp| kp == path.as_path()) {
            continue;
        }
        if std::fs::remove_file(&path).is_ok() {
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_owned();
            manifest.entries.retain(|_, v| v.file_name != fname);
            let _ = std::fs::remove_file(path.with_extension("prism.lock"));
            total_bytes = total_bytes.saturating_sub(len);
            evicted += 1;
        }
    }
    if evicted > 0 {
        let _ = write_cache_manifest_atomic(&manifest_path, &manifest);
    }
    Ok(evicted)
}

/// Zero-copy `ReadOnlyMmap`-backed `.prism` v2/v3 container reader.
pub struct PrismReader {
    mmap: Arc<ReadOnlyMmap>,
    format_version: u32,
    meta: PrismArtifactMetaJson,
    entries: BTreeMap<String, PrismTensorEntry>,
    expert_layout: ExpertLayoutTable,
    o1_lookup: O1LookupTable,
    weight_fingerprint: String,
}

impl PrismReader {
    pub fn open(path: &Path) -> Result<Self, InferError> {
        let mmap = Arc::new(ReadOnlyMmap::open(path)?);
        let bytes = mmap.as_slice();
        if bytes.len() < HEADER_BYTES {
            return Err(InferError::InvalidArtifact(format!(
                ".prism file {} truncated ({} < {HEADER_BYTES})",
                path.display(),
                bytes.len()
            )));
        }
        if &bytes[0..4] != PRISM_MAGIC {
            return Err(InferError::InvalidArtifact(format!(
                "invalid .prism magic in {} (expected PRSM)",
                path.display()
            )));
        }
        let format_version = read_u32_le(bytes, 4);
        if format_version != PRISM_FORMAT_VERSION_V2 && format_version != PRISM_FORMAT_VERSION {
            return Err(InferError::InvalidArtifact(format!(
                "unsupported .prism format_version {format_version} in {} (expected {PRISM_FORMAT_VERSION_V2} or {PRISM_FORMAT_VERSION})",
                path.display()
            )));
        }
        let tensor_count = read_u32_le(bytes, 16) as usize;
        let page_align = read_u32_le(bytes, 20) as usize;
        if page_align != PRISM_PAGE_ALIGN {
            return Err(InferError::InvalidArtifact(format!(
                "unsupported .prism page_align {page_align} (expected {PRISM_PAGE_ALIGN})"
            )));
        }
        let desc_offset = read_u64_le(bytes, 24);
        let names_offset = read_u64_le(bytes, 32);
        let names_len = read_u64_le(bytes, 40);
        let meta_json_offset = read_u64_le(bytes, 48);
        let meta_json_len = read_u64_le(bytes, 56);

        if names_len > MAX_NAMES_BYTES || meta_json_len == 0 || meta_json_len > MAX_META_JSON_BYTES
        {
            return Err(InferError::InvalidArtifact(format!(
                "invalid .prism metadata bounds (names_len={names_len}, meta_json_len={meta_json_len})"
            )));
        }

        let names_slice = checked_slice(bytes, names_offset, names_len, "names table")?;
        let meta_slice = checked_slice(bytes, meta_json_offset, meta_json_len, "meta_json")?;
        let meta: PrismArtifactMetaJson = serde_json::from_slice(meta_slice)?;
        if meta.format_version != format_version {
            return Err(InferError::InvalidArtifact(format!(
                ".prism meta_json format_version {} != header {format_version}",
                meta.format_version
            )));
        }

        let desc_total_len = (tensor_count as u64)
            .checked_mul(DESCRIPTOR_BYTES as u64)
            .ok_or_else(|| InferError::InvalidArtifact(".prism descriptor table overflow".to_owned()))?;
        let desc_slice = checked_slice(bytes, desc_offset, desc_total_len, "descriptor table")?;

        let mut entries = BTreeMap::new();
        for idx in 0..tensor_count {
            let rec = &desc_slice[idx * DESCRIPTOR_BYTES..(idx + 1) * DESCRIPTOR_BYTES];
            let name_hash = read_u64_le(rec, 0);
            let name_off = u64::from(read_u32_le(rec, 8));
            let name_len = u64::from(read_u32_le(rec, 12));
            let name_bytes = checked_slice(names_slice, name_off, name_len, "tensor name")?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|e| InferError::InvalidArtifact(format!("invalid utf8 tensor name: {e}")))?
                .to_owned();
            if fnv1a_64(name.as_bytes()) != name_hash {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism tensor '{name}' hash mismatch"
                )));
            }
            let encoding = PrismTensorEncoding::from_code(read_u32_le(rec, 16))?;
            let rank = read_u32_le(rec, 20) as usize;
            if rank == 0 || rank > 4 {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism tensor '{name}' invalid rank {rank}"
                )));
            }
            let mut shape = Vec::with_capacity(rank);
            for d in 0..rank {
                let dim_u64 = read_u64_le(rec, 24 + d * 8);
                let dim = usize::try_from(dim_u64).map_err(|_| {
                    InferError::InvalidArtifact(format!(".prism dim overflow on '{name}'"))
                })?;
                shape.push(dim);
            }
            let group_size = read_u32_le(rec, 56) as usize;
            let wht_block_size = read_u32_le(rec, 60) as usize;
            let data_offset = read_u64_le(rec, 64);
            let data_len = read_u64_le(rec, 72);
            let scales_offset = read_u64_le(rec, 80);
            let scales_len = read_u64_le(rec, 88);
            let raw_ggml_type = (read_u32_le(rec, 96) == 1).then(|| read_u32_le(rec, 100));

            if data_len > 0 && !data_offset.is_multiple_of(PRISM_PAGE_ALIGN as u64) {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism tensor '{name}' data_offset {data_offset} is not 16KB aligned"
                )));
            }
            let _ = checked_slice(bytes, data_offset, data_len, &name)?;
            if scales_len > 0 {
                if !scales_offset.is_multiple_of(PRISM_PAGE_ALIGN as u64) {
                    return Err(InferError::InvalidArtifact(format!(
                        ".prism tensor '{name}' scales_offset {scales_offset} is not 16KB aligned"
                    )));
                }
                let _ = checked_slice(bytes, scales_offset, scales_len, &name)?;
            }

            entries.insert(
                name.clone(),
                PrismTensorEntry {
                    name,
                    name_hash,
                    shape,
                    encoding,
                    group_size,
                    wht_block_size,
                    data_offset,
                    data_len,
                    scales_offset,
                    scales_len,
                    raw_ggml_type,
                },
            );
        }

        let (expert_layout, o1_lookup) = if format_version == PRISM_FORMAT_VERSION
            && desc_offset >= (HEADER_BYTES + v3::V3_EXT_HEADER_BYTES) as u64
        {
            let ext = &bytes[HEADER_BYTES..HEADER_BYTES + v3::V3_EXT_HEADER_BYTES];
            if &ext[0..4] != v3::V3_EXT_HEADER_MAGIC {
                return Err(InferError::InvalidArtifact(format!(
                    "missing .prism v3 extended header magic in {}",
                    path.display()
                )));
            }
            let expert_count = read_u32_le(ext, 4) as usize;
            let expert_offset = read_u64_le(ext, 8);
            let o1_count = read_u32_le(ext, 16) as usize;
            let o1_offset = read_u64_le(ext, 24);
            let file_len = bytes.len() as u64;

            let expert_table = if expert_count > 0 {
                let v2_len = (expert_count as u64).checked_mul(v3::EXPERT_LAYOUT_RECORD_BYTES as u64);
                let legacy_len = (expert_count as u64)
                    .checked_mul(v3::EXPERT_LAYOUT_LEGACY_RECORD_BYTES as u64);
                let use_v2 = v2_len.is_some_and(|len| {
                    let end = expert_offset.saturating_add(len);
                    end <= file_len
                        && if o1_count > 0 {
                            align_up(end, 64) == o1_offset
                        } else {
                            end == file_len
                        }
                });
                if let Some(len) = v2_len.filter(|_| use_v2) {
                    let slice = checked_slice(bytes, expert_offset, len, "expert_layout")?;
                    ExpertLayoutTable::decode_records(slice, expert_count, file_len)?
                } else {
                    let len = legacy_len.ok_or_else(|| {
                        InferError::InvalidArtifact(".prism v3 ExpertLayoutTable overflow".to_owned())
                    })?;
                    let slice = checked_slice(bytes, expert_offset, len, "expert_layout")?;
                    ExpertLayoutTable::decode_legacy_records(slice, expert_count, file_len)?
                }
            } else {
                ExpertLayoutTable::new()
            };

            let o1_table = if o1_count > 0 {
                let o1_bytes_len = (o1_count as u64)
                    .checked_mul(v3::O1_LOOKUP_RECORD_BYTES as u64)
                    .ok_or_else(|| {
                        InferError::InvalidArtifact(".prism v3 O1LookupTable overflow".to_owned())
                    })?;
                let slice = checked_slice(bytes, o1_offset, o1_bytes_len, "o1_lookup")?;
                O1LookupTable::decode_records(slice, o1_count, file_len)?
            } else {
                O1LookupTable::new()
            };
            (expert_table, o1_table)
        } else {
            (ExpertLayoutTable::new(), O1LookupTable::new())
        };

        let weight_fingerprint =
            compute_prism_reader_fingerprint(bytes, &meta, &entries, &expert_layout, &o1_lookup)?;

        Ok(Self {
            mmap,
            format_version,
            meta,
            entries,
            expert_layout,
            o1_lookup,
            weight_fingerprint,
        })
    }

    #[must_use]
    pub const fn format_version(&self) -> u32 {
        self.format_version
    }

    #[must_use]
    pub fn metadata(&self) -> &PrismArtifactMetaJson {
        &self.meta
    }

    #[must_use]
    pub fn expert_layout(&self) -> &ExpertLayoutTable {
        &self.expert_layout
    }

    #[must_use]
    pub fn o1_lookup(&self) -> &O1LookupTable {
        &self.o1_lookup
    }

    /// Returns the unpadded `(gate+up+down)` payload slice for `(layer_idx, expert_id)` from mmap.
    #[must_use]
    pub fn expert_blob_bytes(&self, layer_idx: u16, expert_id: u16) -> Option<&[u8]> {
        let span = self.expert_layout.get(layer_idx, expert_id)?;
        let start = usize::try_from(span.file_offset).ok()?;
        let payload_len = usize::try_from(span.payload_bytes()).ok()?;
        let end = start.checked_add(payload_len)?;
        self.mmap.as_slice().get(start..end)
    }

    /// Returns the content-backed SHA-256 weight fingerprint over `.prism` metadata,
    /// tensor descriptors, and weight/scale payload digests.
    #[must_use]
    pub fn weight_fingerprint(&self) -> &str {
        &self.weight_fingerprint
    }

    #[must_use]
    pub fn mmap(&self) -> &Arc<ReadOnlyMmap> {
        &self.mmap
    }

    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&PrismTensorEntry> {
        self.entries.get(name)
    }

    #[must_use]
    pub fn tensor_names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// Returns a zero-copy 2D quantized/half GGML view when the tensor holds raw GGML blocks.
    #[must_use]
    pub fn raw_2d_view(&self, name: &str) -> Option<crate::loader::gguf::GgmlRawView> {
        let entry = self.entries.get(name)?;
        let raw_ty = entry.raw_ggml_type?;
        if entry.shape.len() != 2 {
            return None;
        }
        let ggml_ty = crate::loader::gguf::GgmlType::from_u32(raw_ty);
        let kind = ggml_ty.to_hal_quant_kind()?;
        let (blk_elems, blk_bytes) = ggml_ty.block_layout()?;
        let out_dim = entry.shape[0];
        let in_dim = entry.shape[1];
        if in_dim == 0 || out_dim == 0 || !in_dim.is_multiple_of(blk_elems) {
            return None;
        }
        let row_bytes = (in_dim / blk_elems).checked_mul(blk_bytes)?;
        let expected_len = u64::try_from(out_dim.checked_mul(row_bytes)?).ok()?;
        if expected_len != entry.data_len {
            return None;
        }
        let byte_offset = usize::try_from(entry.data_offset).ok()?;
        let byte_len = usize::try_from(entry.data_len).ok()?;
        let end = byte_offset.checked_add(byte_len)?;
        if end > self.mmap.len() {
            return None;
        }
        Some(crate::loader::gguf::GgmlRawView {
            kind,
            out_dim,
            in_dim,
            mmap: Arc::clone(&self.mmap),
            byte_offset,
            byte_len,
        })
    }

    /// Reads a float tensor (`F32`, `F16`, `Bf16`, or raw GGML) as `(shape, Vec<f32>)`.
    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), InferError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing .prism tensor '{name}'")))?;
        let raw = checked_slice(self.mmap.as_slice(), entry.data_offset, entry.data_len, name)?;
        if let Some(raw_ty) = entry.raw_ggml_type {
            let ggml_ty = crate::loader::gguf::GgmlType::from_u32(raw_ty);
            let n_elems = entry.shape.iter().copied().product::<usize>();
            let mut vals = vec![0.0f32; n_elems];
            crate::loader::gguf::dequantize_raw_blocks(ggml_ty, raw, &mut vals)?;
            return Ok((entry.shape.clone(), vals));
        }
        let vals = match entry.encoding {
            PrismTensorEncoding::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            PrismTensorEncoding::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f32())
                .collect(),
            PrismTensorEncoding::Bf16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect(),
            PrismTensorEncoding::I64 => {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism tensor '{name}' is I64, not float"
                )));
            }
            PrismTensorEncoding::W8Hadamard | PrismTensorEncoding::W4Hadamard => {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism tensor '{name}' is Hadamard-quantized ({:?}); load via read_w8_matrix/read_w4_matrix",
                    entry.encoding
                )));
            }
        };
        Ok((entry.shape.clone(), vals))
    }

    /// Reads an `I64` tensor as `(shape, Vec<i64>)`.
    pub fn read_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>), InferError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing .prism tensor '{name}'")))?;
        if entry.encoding != PrismTensorEncoding::I64 {
            return Err(InferError::InvalidArtifact(format!(
                ".prism tensor '{name}' expected I64, got {:?}",
                entry.encoding
            )));
        }
        let raw = checked_slice(self.mmap.as_slice(), entry.data_offset, entry.data_len, name)?;
        let vals = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| i64::from_le_bytes(b))
            .collect();
        Ok((entry.shape.clone(), vals))
    }

    /// Reads a contiguous element slice `[elem_offset .. elem_offset + elem_count]` from an `F32`/`F16`/`Bf16` tensor.
    pub fn read_f32_slice(
        &self,
        name: &str,
        elem_offset: usize,
        elem_count: usize,
    ) -> Result<Vec<f32>, InferError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing .prism tensor '{name}'")))?;
        if let Some(raw_ty) = entry.raw_ggml_type {
            let ggml_ty = crate::loader::gguf::GgmlType::from_u32(raw_ty);
            let (blk_elems, blk_bytes) = ggml_ty.block_layout().ok_or_else(|| {
                InferError::UnsupportedArchitecture(format!(
                    "unsupported raw GGML tensor type {raw_ty} for '{name}'"
                ))
            })?;
            let n_elems = entry.shape.iter().copied().product::<usize>();
            let end_elem = elem_offset.checked_add(elem_count).ok_or_else(|| {
                InferError::InvalidArtifact(format!(".prism slice range overflow on '{name}'"))
            })?;
            if end_elem > n_elems {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism slice [{elem_offset}..+{elem_count}] out of bounds ({n_elems}) for '{name}'"
                )));
            }
            let first_blk = elem_offset / blk_elems;
            let last_blk_excl = end_elem.div_ceil(blk_elems);
            let span_blks = last_blk_excl.saturating_sub(first_blk);
            let byte_off = (first_blk * blk_bytes) as u64;
            let byte_len = (span_blks * blk_bytes) as u64;
            if byte_off.checked_add(byte_len).is_none_or(|end| end > entry.data_len) {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism GGML slice [{elem_offset}..+{elem_count}] exceeds data_len for '{name}'"
                )));
            }
            let raw = checked_slice(
                self.mmap.as_slice(),
                entry.data_offset + byte_off,
                byte_len,
                name,
            )?;
            if elem_offset.is_multiple_of(blk_elems) && elem_count.is_multiple_of(blk_elems) {
                let mut out = vec![0.0f32; elem_count];
                crate::loader::gguf::dequantize_raw_blocks(ggml_ty, raw, &mut out)?;
                return Ok(out);
            }
            let mut span_f32 = vec![0.0f32; span_blks * blk_elems];
            crate::loader::gguf::dequantize_raw_blocks(ggml_ty, raw, &mut span_f32)?;
            let local_start = elem_offset - first_blk * blk_elems;
            return Ok(span_f32[local_start..local_start + elem_count].to_vec());
        }
        let elem_bytes = entry.encoding.float_elem_bytes().ok_or_else(|| {
            InferError::InvalidArtifact(format!(
                ".prism tensor '{name}' ({:?}) does not support element float slicing",
                entry.encoding
            ))
        })?;
        let byte_off = u64::try_from(elem_offset.saturating_mul(elem_bytes))
            .map_err(|_| InferError::InvalidArtifact(format!("slice offset overflow on '{name}'")))?;
        let byte_len = u64::try_from(elem_count.saturating_mul(elem_bytes))
            .map_err(|_| InferError::InvalidArtifact(format!("slice len overflow on '{name}'")))?;
        if byte_off.checked_add(byte_len).is_none_or(|end| end > entry.data_len) {
            return Err(InferError::InvalidArtifact(format!(
                ".prism slice [{elem_offset}..+{elem_count}] out of bounds for '{name}'"
            )));
        }
        let raw = checked_slice(
            self.mmap.as_slice(),
            entry.data_offset + byte_off,
            byte_len,
            name,
        )?;
        let mut out = vec![0.0f32; elem_count];
        decode_prism_float_into(entry.encoding, raw, &mut out)?;
        Ok(out)
    }

    /// Reads a single row (`row_idx`) of a 2D float tensor directly from `ReadOnlyMmap` with zero heap allocation.
    pub fn read_row_f32(&self, name: &str, row_idx: usize, out: &mut [f32]) -> Result<(), InferError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing .prism tensor '{name}'")))?;
        if entry.shape.len() != 2 {
            return Err(InferError::InvalidArtifact(format!(
                ".prism row read requires 2D tensor for '{name}', got {:?}",
                entry.shape
            )));
        }
        let (rows, cols) = (entry.shape[0], entry.shape[1]);
        if row_idx >= rows || out.len() != cols {
            return Err(InferError::InvalidArtifact(format!(
                ".prism row {row_idx}/{rows} or len {}/{cols} out of bounds for '{name}'",
                out.len()
            )));
        }
        if let Some(raw_ty) = entry.raw_ggml_type {
            let ggml_ty = crate::loader::gguf::GgmlType::from_u32(raw_ty);
            let (blk_elems, blk_bytes) = ggml_ty.block_layout().ok_or_else(|| {
                InferError::UnsupportedArchitecture(format!(
                    "unsupported raw GGML tensor type {raw_ty} for '{name}'"
                ))
            })?;
            if !cols.is_multiple_of(blk_elems) {
                return Err(InferError::InvalidArtifact(format!(
                    ".prism GGML row width {cols} not divisible by block {blk_elems} for '{name}'"
                )));
            }
            let row_bytes = (cols / blk_elems) * blk_bytes;
            let byte_off = u64::try_from(row_idx.saturating_mul(row_bytes))
                .map_err(|_| InferError::InvalidArtifact(format!("row offset overflow on '{name}'")))?;
            let raw = checked_slice(
                self.mmap.as_slice(),
                entry.data_offset + byte_off,
                row_bytes as u64,
                name,
            )?;
            return crate::loader::gguf::dequantize_raw_blocks(ggml_ty, raw, out);
        }
        let elem_bytes = entry.encoding.float_elem_bytes().ok_or_else(|| {
            InferError::InvalidArtifact(format!(
                ".prism tensor '{name}' ({:?}) is not a row-indexable float table",
                entry.encoding
            ))
        })?;
        let row_bytes = cols.saturating_mul(elem_bytes);
        let byte_off = u64::try_from(row_idx.saturating_mul(row_bytes))
            .map_err(|_| InferError::InvalidArtifact(format!("row offset overflow on '{name}'")))?;
        let raw = checked_slice(
            self.mmap.as_slice(),
            entry.data_offset + byte_off,
            row_bytes as u64,
            name,
        )?;
        decode_prism_float_into(entry.encoding, raw, out)
    }

    pub fn read_w8_matrix(&self, name: &str) -> Result<QuantizedW8Matrix, InferError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing .prism tensor '{name}'")))?;
        if entry.encoding != PrismTensorEncoding::W8Hadamard || entry.shape.len() != 2 {
            return Err(InferError::InvalidArtifact(format!(
                "tensor '{name}' is not W8Hadamard 2D matrix"
            )));
        }
        let q_raw = checked_slice(self.mmap.as_slice(), entry.data_offset, entry.data_len, name)?;
        let s_raw = checked_slice(
            self.mmap.as_slice(),
            entry.scales_offset,
            entry.scales_len,
            name,
        )?;
        let weights_q8: Vec<i8> = q_raw.iter().map(|&b| b as i8).collect();
        let scales: Vec<f32> = s_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        Ok(QuantizedW8Matrix {
            out_dim: entry.shape[0],
            in_dim: entry.shape[1],
            group_size: entry.group_size,
            wht_block_size: entry.wht_block_size,
            weights_q8,
            scales,
            mmap_span: Some(Box::new(PrismMmapSpan {
                mmap: Arc::clone(&self.mmap),
                data_offset: entry.data_offset as usize,
                data_len: entry.data_len as usize,
                scales_offset: entry.scales_offset as usize,
                scales_len: entry.scales_len as usize,
            })),
        })
    }

    pub fn read_w4_matrix(&self, name: &str) -> Result<QuantizedW4Matrix, InferError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing .prism tensor '{name}'")))?;
        if entry.encoding != PrismTensorEncoding::W4Hadamard || entry.shape.len() != 2 {
            return Err(InferError::InvalidArtifact(format!(
                "tensor '{name}' is not W4Hadamard 2D matrix"
            )));
        }
        let q_raw = checked_slice(self.mmap.as_slice(), entry.data_offset, entry.data_len, name)?;
        let s_raw = checked_slice(
            self.mmap.as_slice(),
            entry.scales_offset,
            entry.scales_len,
            name,
        )?;
        let scales: Vec<f32> = s_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        Ok(QuantizedW4Matrix {
            out_dim: entry.shape[0],
            in_dim: entry.shape[1],
            group_size: entry.group_size,
            wht_block_size: entry.wht_block_size,
            weights_q4_packed: q_raw.to_vec(),
            scales,
            mmap_span: Some(Box::new(PrismMmapSpan {
                mmap: Arc::clone(&self.mmap),
                data_offset: entry.data_offset as usize,
                data_len: entry.data_len as usize,
                scales_offset: entry.scales_offset as usize,
                scales_len: entry.scales_len as usize,
            })),
        })
    }
}

pub(super) struct StreamingQuantizedSpec<'a> {
    pub idx: usize,
    pub shape: &'a [usize],
    pub encoding: PrismTensorEncoding,
    pub group_size: usize,
    pub wht_block_size: usize,
    pub data_len: u64,
    pub scales_len: u64,
}

struct QuantizedSectionSpec<'a> {
    idx: usize,
    shape: &'a [usize],
    encoding: PrismTensorEncoding,
    group_size: usize,
    wht_block_size: usize,
    q_bytes: &'a [u8],
    s_bytes: &'a [u8],
}

struct DescriptorSpec<'a> {
    idx: usize,
    shape: &'a [usize],
    encoding: PrismTensorEncoding,
    group_size: usize,
    wht_block_size: usize,
    data_offset: u64,
    data_len: u64,
    scales_offset: u64,
    scales_len: u64,
}

struct StreamingPrismWriter {
    target_path: PathBuf,
    tmp_path: PathBuf,
    _lock: Option<FileLockGuard>,
    writer: BufWriter<File>,
    names_blob: Vec<u8>,
    name_spans: Vec<(u32, u32, u64)>,
    descriptors: Vec<[u8; DESCRIPTOR_BYTES]>,
    expert_layout: ExpertLayoutTable,
    o1_lookup: O1LookupTable,
    desc_offset: u64,
    names_offset: u64,
    meta_json_offset: u64,
    first_payload: u64,
    cursor: u64,
    hal_abi_version: u32,
    weight_layout_ver: u32,
}

impl StreamingPrismWriter {
    fn begin(
        target_path: &Path,
        names: &[String],
        meta: &PrismArtifactMetaJson,
        acquire_lock: bool,
    ) -> Result<Self, InferError> {
        if let Some(parent) = target_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let lock = if acquire_lock {
            let lock_path = PathBuf::from(format!("{}.lock", target_path.display()));
            Some(FileLockGuard::acquire(&lock_path)?)
        } else {
            None
        };

        let mut names_blob = Vec::new();
        let mut name_spans = Vec::with_capacity(names.len());
        for name in names {
            let off = u32::try_from(names_blob.len()).map_err(|_| {
                InferError::InvalidArtifact(".prism names table exceeds 4GiB".to_owned())
            })?;
            let len = u32::try_from(name.len()).map_err(|_| {
                InferError::InvalidArtifact(".prism tensor name too long".to_owned())
            })?;
            names_blob.extend_from_slice(name.as_bytes());
            name_spans.push((off, len, fnv1a_64(name.as_bytes())));
        }
        let meta_bytes = serde_json::to_vec_pretty(meta)?;

        let desc_offset = (HEADER_BYTES + v3::V3_EXT_HEADER_BYTES) as u64;
        let desc_len = (names.len() as u64) * (DESCRIPTOR_BYTES as u64);
        let names_offset = desc_offset + desc_len;
        let meta_json_offset = names_offset + (names_blob.len() as u64);
        let first_payload = align_up(
            meta_json_offset + (meta_bytes.len() as u64) + 128,
            PRISM_PAGE_ALIGN as u64,
        );

        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp_path = PathBuf::from(format!(
            "{}.tmp.{}.{}",
            target_path.display(),
            std::process::id(),
            nonce
        ));
        let mut file = File::create(&tmp_path)?;
        file.seek(SeekFrom::Start(first_payload))?;

        Ok(Self {
            target_path: target_path.to_path_buf(),
            tmp_path,
            _lock: lock,
            writer: BufWriter::with_capacity(1024 * 1024, file),
            names_blob,
            name_spans,
            descriptors: vec![[0u8; DESCRIPTOR_BYTES]; names.len()],
            expert_layout: ExpertLayoutTable::new(),
            o1_lookup: O1LookupTable::new(),
            desc_offset,
            names_offset,
            meta_json_offset,
            first_payload,
            cursor: first_payload,
            hal_abi_version: meta.hal_abi_version,
            weight_layout_ver: meta.weight_layout_ver,
        })
    }

    pub(super) fn expert_layout_mut(&mut self) -> &mut ExpertLayoutTable {
        &mut self.expert_layout
    }

    pub(super) fn o1_lookup_mut(&mut self) -> &mut O1LookupTable {
        &mut self.o1_lookup
    }

    pub(super) fn set_descriptor_raw_ggml_type(&mut self, idx: usize, raw_ggml_type: u32) {
        if let Some(rec) = self.descriptors.get_mut(idx) {
            rec[96..100].copy_from_slice(&1u32.to_le_bytes());
            rec[100..104].copy_from_slice(&raw_ggml_type.to_le_bytes());
        }
    }

    pub(super) fn write_item_returning_span(
        &mut self,
        idx: usize,
        item: &PrismWriteTensor<'_>,
    ) -> Result<(u64, u64, usize, usize), InferError> {
        match item {
            PrismWriteTensor::F32 { shape, data, .. } => {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let off = self.align_cursor()?;
                self.writer.write_all(&bytes)?;
                let len = bytes.len() as u64;
                self.cursor = off + len;
                self.record_descriptor(DescriptorSpec {
                    idx,
                    shape,
                    encoding: PrismTensorEncoding::F32,
                    group_size: 0,
                    wht_block_size: 1,
                    data_offset: off,
                    data_len: len,
                    scales_offset: 0,
                    scales_len: 0,
                })?;
                Ok((off, len, shape.first().copied().unwrap_or(0), 4))
            }
            PrismWriteTensor::F16 {
                shape, raw_bytes, ..
            } => {
                let off = self.align_cursor()?;
                self.writer.write_all(raw_bytes)?;
                let len = raw_bytes.len() as u64;
                self.cursor = off + len;
                self.record_descriptor(DescriptorSpec {
                    idx,
                    shape,
                    encoding: PrismTensorEncoding::F16,
                    group_size: 0,
                    wht_block_size: 1,
                    data_offset: off,
                    data_len: len,
                    scales_offset: 0,
                    scales_len: 0,
                })?;
                Ok((off, len, shape.first().copied().unwrap_or(0), 2))
            }
            PrismWriteTensor::Bf16 {
                shape, raw_bytes, ..
            } => {
                let off = self.align_cursor()?;
                self.writer.write_all(raw_bytes)?;
                let len = raw_bytes.len() as u64;
                self.cursor = off + len;
                self.record_descriptor(DescriptorSpec {
                    idx,
                    shape,
                    encoding: PrismTensorEncoding::Bf16,
                    group_size: 0,
                    wht_block_size: 1,
                    data_offset: off,
                    data_len: len,
                    scales_offset: 0,
                    scales_len: 0,
                })?;
                Ok((off, len, shape.first().copied().unwrap_or(0), 2))
            }
            PrismWriteTensor::I64 { shape, data, .. } => {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let off = self.align_cursor()?;
                self.writer.write_all(&bytes)?;
                let len = bytes.len() as u64;
                self.cursor = off + len;
                self.record_descriptor(DescriptorSpec {
                    idx,
                    shape,
                    encoding: PrismTensorEncoding::I64,
                    group_size: 0,
                    wht_block_size: 1,
                    data_offset: off,
                    data_len: len,
                    scales_offset: 0,
                    scales_len: 0,
                })?;
                Ok((off, len, shape.first().copied().unwrap_or(0), 8))
            }
            PrismWriteTensor::W8Hadamard { mat, .. } => {
                let q_bytes = bytemuck::cast_slice::<i8, u8>(&mat.weights_q8);
                let s_bytes: Vec<u8> = mat.scales.iter().flat_map(|v| v.to_le_bytes()).collect();
                let data_offset = self.align_cursor()?;
                self.writer.write_all(q_bytes)?;
                let data_len = q_bytes.len() as u64;
                self.cursor = data_offset + data_len;
                let scales_offset = self.align_cursor()?;
                self.writer.write_all(&s_bytes)?;
                let scales_len = s_bytes.len() as u64;
                self.cursor = scales_offset + scales_len;
                self.record_descriptor(DescriptorSpec {
                    idx,
                    shape: &[mat.out_dim, mat.in_dim],
                    encoding: PrismTensorEncoding::W8Hadamard,
                    group_size: mat.group_size,
                    wht_block_size: mat.wht_block_size,
                    data_offset,
                    data_len,
                    scales_offset,
                    scales_len,
                })?;
                Ok((data_offset, data_len, mat.out_dim, 1))
            }
            PrismWriteTensor::W4Hadamard { mat, .. } => {
                let s_bytes: Vec<u8> = mat.scales.iter().flat_map(|v| v.to_le_bytes()).collect();
                let data_offset = self.align_cursor()?;
                self.writer.write_all(&mat.weights_q4_packed)?;
                let data_len = mat.weights_q4_packed.len() as u64;
                self.cursor = data_offset + data_len;
                let scales_offset = self.align_cursor()?;
                self.writer.write_all(&s_bytes)?;
                let scales_len = s_bytes.len() as u64;
                self.cursor = scales_offset + scales_len;
                self.record_descriptor(DescriptorSpec {
                    idx,
                    shape: &[mat.out_dim, mat.in_dim],
                    encoding: PrismTensorEncoding::W4Hadamard,
                    group_size: mat.group_size,
                    wht_block_size: mat.wht_block_size,
                    data_offset,
                    data_len,
                    scales_offset,
                    scales_len,
                })?;
                Ok((data_offset, data_len, mat.out_dim, 1))
            }
        }
    }

    pub(super) fn write_streaming_single_section<F>(
        &mut self,
        idx: usize,
        shape: &[usize],
        encoding: PrismTensorEncoding,
        data_len: u64,
        mut stream_fn: F,
    ) -> Result<u64, InferError>
    where
        F: FnMut(&mut dyn Write) -> Result<(), InferError>,
    {
        let data_offset = self.align_cursor()?;
        stream_fn(&mut self.writer)?;
        self.cursor = data_offset + data_len;
        self.record_descriptor(DescriptorSpec {
            idx,
            shape,
            encoding,
            group_size: 0,
            wht_block_size: 1,
            data_offset,
            data_len,
            scales_offset: 0,
            scales_len: 0,
        })?;
        Ok(data_offset)
    }

    pub(super) fn write_streaming_quantized_sections<F>(
        &mut self,
        spec: StreamingQuantizedSpec<'_>,
        mut stream_fn: F,
    ) -> Result<u64, InferError>
    where
        F: FnMut(bool, &mut dyn Write) -> Result<(), InferError>,
    {
        let data_offset = self.align_cursor()?;
        stream_fn(false, &mut self.writer)?;
        self.cursor = data_offset + spec.data_len;

        let scales_offset = self.align_cursor()?;
        stream_fn(true, &mut self.writer)?;
        self.cursor = scales_offset + spec.scales_len;

        self.record_descriptor(DescriptorSpec {
            idx: spec.idx,
            shape: spec.shape,
            encoding: spec.encoding,
            group_size: spec.group_size,
            wht_block_size: spec.wht_block_size,
            data_offset,
            data_len: spec.data_len,
            scales_offset,
            scales_len: spec.scales_len,
        })?;
        Ok(data_offset)
    }

    pub(super) fn write_aligned_blob_section<F>(
        &mut self,
        blob_len: u64,
        mut stream_fn: F,
    ) -> Result<u64, InferError>
    where
        F: FnMut(&mut dyn Write) -> Result<(), InferError>,
    {
        let offset = self.align_cursor()?;
        stream_fn(&mut self.writer)?;
        self.cursor = offset + blob_len;
        Ok(offset)
    }

    fn write_single_section(
        &mut self,
        idx: usize,
        shape: &[usize],
        encoding: PrismTensorEncoding,
        data_bytes: &[u8],
    ) -> Result<(), InferError> {
        let data_offset = self.align_cursor()?;
        self.writer.write_all(data_bytes)?;
        let data_len = data_bytes.len() as u64;
        self.cursor = data_offset + data_len;
        self.record_descriptor(DescriptorSpec {
            idx,
            shape,
            encoding,
            group_size: 0,
            wht_block_size: 1,
            data_offset,
            data_len,
            scales_offset: 0,
            scales_len: 0,
        })
    }

    fn write_quantized_sections(&mut self, spec: QuantizedSectionSpec<'_>) -> Result<(), InferError> {
        let data_offset = self.align_cursor()?;
        self.writer.write_all(spec.q_bytes)?;
        let data_len = spec.q_bytes.len() as u64;
        self.cursor = data_offset + data_len;

        let scales_offset = self.align_cursor()?;
        self.writer.write_all(spec.s_bytes)?;
        let scales_len = spec.s_bytes.len() as u64;
        self.cursor = scales_offset + scales_len;

        self.record_descriptor(DescriptorSpec {
            idx: spec.idx,
            shape: spec.shape,
            encoding: spec.encoding,
            group_size: spec.group_size,
            wht_block_size: spec.wht_block_size,
            data_offset,
            data_len,
            scales_offset,
            scales_len,
        })
    }

    fn align_cursor(&mut self) -> Result<u64, InferError> {
        let aligned = align_up(self.cursor, PRISM_PAGE_ALIGN as u64);
        if aligned > self.cursor {
            let pad = (aligned - self.cursor) as usize;
            const ZEROS: [u8; 4096] = [0u8; 4096];
            let mut rem = pad;
            while rem > 0 {
                let chunk = rem.min(ZEROS.len());
                self.writer.write_all(&ZEROS[..chunk])?;
                rem -= chunk;
            }
            self.cursor = aligned;
        }
        Ok(self.cursor)
    }

    fn record_descriptor(&mut self, spec: DescriptorSpec<'_>) -> Result<(), InferError> {
        if spec.shape.is_empty() || spec.shape.len() > 4 {
            return Err(InferError::InvalidArtifact(format!(
                ".prism supports tensor rank 1..=4, got {:?}",
                spec.shape
            )));
        }
        let (name_off, name_len, name_hash) = self.name_spans[spec.idx];
        let mut rec = [0u8; DESCRIPTOR_BYTES];
        rec[0..8].copy_from_slice(&name_hash.to_le_bytes());
        rec[8..12].copy_from_slice(&name_off.to_le_bytes());
        rec[12..16].copy_from_slice(&name_len.to_le_bytes());
        rec[16..20].copy_from_slice(&spec.encoding.to_code().to_le_bytes());
        rec[20..24].copy_from_slice(&(spec.shape.len() as u32).to_le_bytes());
        for (d, &dim) in spec.shape.iter().enumerate() {
            let off = 24 + d * 8;
            rec[off..off + 8].copy_from_slice(&(dim as u64).to_le_bytes());
        }
        rec[56..60].copy_from_slice(&(spec.group_size as u32).to_le_bytes());
        rec[60..64].copy_from_slice(&(spec.wht_block_size as u32).to_le_bytes());
        rec[64..72].copy_from_slice(&spec.data_offset.to_le_bytes());
        rec[72..80].copy_from_slice(&spec.data_len.to_le_bytes());
        rec[80..88].copy_from_slice(&spec.scales_offset.to_le_bytes());
        rec[88..96].copy_from_slice(&spec.scales_len.to_le_bytes());
        self.descriptors[spec.idx] = rec;
        Ok(())
    }

    fn finish(mut self, final_meta: &PrismArtifactMetaJson) -> Result<(), InferError> {
        let meta_bytes = serde_json::to_vec_pretty(final_meta)?;
        let meta_end = self.meta_json_offset.saturating_add(meta_bytes.len() as u64);
        if meta_end > self.first_payload {
            return Err(InferError::InvalidArtifact(
                ".prism final metadata exceeds pre-allocated header page".to_owned(),
            ));
        }

        // Align payload tail to 16KB and append v3 ExpertLayoutTable + O1LookupTable when present.
        let expert_count = self.expert_layout.len();
        let o1_count = self.o1_lookup.len();
        let mut expert_layout_offset = 0u64;
        let mut o1_lookup_offset = 0u64;
        if expert_count > 0 || o1_count > 0 {
            let tail_off = self.align_cursor()?;
            if expert_count > 0 {
                expert_layout_offset = tail_off;
                let encoded = self.expert_layout.encode_records();
                self.writer.write_all(&encoded)?;
                self.cursor = tail_off + (encoded.len() as u64);
            }
            if o1_count > 0 {
                let o1_off = align_up(self.cursor, 64);
                if o1_off > self.cursor {
                    let pad = (o1_off - self.cursor) as usize;
                    let zeros = vec![0u8; pad];
                    self.writer.write_all(&zeros)?;
                    self.cursor = o1_off;
                }
                o1_lookup_offset = o1_off;
                let encoded = self.o1_lookup.encode_records();
                self.writer.write_all(&encoded)?;
                self.cursor = o1_off + (encoded.len() as u64);
            }
        }

        self.writer.flush()?;
        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| InferError::Io(e.into_error()))?;

        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..4].copy_from_slice(PRISM_MAGIC);
        hdr[4..8].copy_from_slice(&PRISM_FORMAT_VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&self.hal_abi_version.to_le_bytes());
        hdr[12..16].copy_from_slice(&self.weight_layout_ver.to_le_bytes());
        hdr[16..20].copy_from_slice(&(self.descriptors.len() as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(PRISM_PAGE_ALIGN as u32).to_le_bytes());
        hdr[24..32].copy_from_slice(&self.desc_offset.to_le_bytes());
        hdr[32..40].copy_from_slice(&self.names_offset.to_le_bytes());
        hdr[40..48].copy_from_slice(&(self.names_blob.len() as u64).to_le_bytes());
        hdr[48..56].copy_from_slice(&self.meta_json_offset.to_le_bytes());
        hdr[56..64].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());

        let mut ext = [0u8; v3::V3_EXT_HEADER_BYTES];
        ext[0..4].copy_from_slice(v3::V3_EXT_HEADER_MAGIC);
        ext[4..8].copy_from_slice(&(expert_count as u32).to_le_bytes());
        ext[8..16].copy_from_slice(&expert_layout_offset.to_le_bytes());
        ext[16..20].copy_from_slice(&(o1_count as u32).to_le_bytes());
        ext[20..24].copy_from_slice(&0u32.to_le_bytes());
        ext[24..32].copy_from_slice(&o1_lookup_offset.to_le_bytes());

        file.seek(SeekFrom::Start(0))?;
        file.write_all(&hdr)?;
        file.write_all(&ext)?;
        for rec in &self.descriptors {
            file.write_all(rec)?;
        }
        file.write_all(&self.names_blob)?;
        file.write_all(&meta_bytes)?;
        file.sync_all()?;
        drop(file);

        std::fs::rename(&self.tmp_path, &self.target_path)?;
        Ok(())
    }
}

fn should_quantize_2d_linear(name: &str, shape: &[usize], quant: QuantizationMode) -> bool {
    if quant == QuantizationMode::Float || shape.len() != 2 {
        return false;
    }
    let (out_dim, in_dim) = (shape[0], shape[1]);
    if out_dim == 0 || in_dim < 32 || !name.ends_with(".weight") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    // Never Hadamard-quantize token embeddings, norm vectors, MoE router gates, conv1d, SSM logs, or PLE tables.
    if lower.contains("embed_tokens")
        || lower.contains("token_embd")
        || lower.contains("wte")
        || lower.contains("wpe")
        || lower.contains("position_embedding")
        || lower.contains("pos_embed")
        || lower.contains("patch_embed")
        || lower.contains("norm")
        || lower.contains("router")
        || lower.ends_with("mlp.gate.weight")
        || lower.contains("shared_expert_gate")
        || lower.contains("conv")
        || lower.contains("a_log")
        || lower.contains("ple_embed")
        || lower.contains("ngram")
    {
        return false;
    }
    true
}

fn decode_prism_float_into(
    encoding: PrismTensorEncoding,
    raw: &[u8],
    out: &mut [f32],
) -> Result<(), InferError> {
    match encoding {
        PrismTensorEncoding::F32 => {
            for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                *dst = f32::from_le_bytes(b);
            }
        }
        PrismTensorEncoding::F16 => {
            for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *dst = f16::from_le_bytes(b).to_f32();
            }
        }
        PrismTensorEncoding::Bf16 => {
            for (dst, &b) in out.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *dst = bf16::from_le_bytes(b).to_f32();
            }
        }
        other => {
            return Err(InferError::InvalidArtifact(format!(
                "unsupported float decode encoding {other:?}"
            )));
        }
    }
    Ok(())
}

/// Computes a deterministic content-backed SHA-256 weight fingerprint for a `.prism` file.
///
/// Hashes container metadata, tensor descriptors, and tensor weight/scale payload digests
/// so hot-reloading modified weights with identical file sizes always invalidates stale caches.
pub fn compute_weight_content_fingerprint(path: &Path) -> Result<String, InferError> {
    let reader = PrismReader::open(path)?;
    Ok(reader.weight_fingerprint().to_owned())
}

fn hash_shape(hasher: &mut Sha256, encoding: PrismTensorEncoding, shape: &[usize]) {
    hasher.update(encoding.to_code().to_le_bytes());
    hasher.update((shape.len() as u64).to_le_bytes());
    for &d in shape {
        hasher.update((d as u64).to_le_bytes());
    }
}

fn hash_content_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    if bytes.len() <= CONTENT_FULL_HASH_THRESHOLD_BYTES {
        hasher.update(bytes);
        return;
    }
    let mid_start = (bytes.len() - CONTENT_SAMPLE_BLOCK_BYTES) / 2;
    hasher.update(&bytes[..CONTENT_SAMPLE_BLOCK_BYTES]);
    hasher.update(&bytes[mid_start..mid_start + CONTENT_SAMPLE_BLOCK_BYTES]);
    hasher.update(&bytes[bytes.len() - CONTENT_SAMPLE_BLOCK_BYTES..]);
}

fn compute_prism_reader_fingerprint(
    bytes: &[u8],
    meta: &PrismArtifactMetaJson,
    entries: &BTreeMap<String, PrismTensorEntry>,
    expert_layout: &ExpertLayoutTable,
    o1_lookup: &O1LookupTable,
) -> Result<String, InferError> {
    let mut hasher = Sha256::new();
    hasher.update(b"prism.weight_content_fp.v1\0");
    hasher.update(meta.format_version.to_le_bytes());
    hasher.update(meta.hal_abi_version.to_le_bytes());
    hasher.update(meta.weight_layout_ver.to_le_bytes());
    hasher.update((meta.quant_scheme.len() as u64).to_le_bytes());
    hasher.update(meta.quant_scheme.as_bytes());
    hasher.update((meta.hal_arch_tag.len() as u64).to_le_bytes());
    hasher.update(meta.hal_arch_tag.as_bytes());
    hasher.update((meta.tensor_count as u64).to_le_bytes());

    for (name, entry) in entries {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hash_shape(&mut hasher, entry.encoding, &entry.shape);
        hasher.update((entry.group_size as u64).to_le_bytes());
        hasher.update((entry.wht_block_size as u64).to_le_bytes());
        hasher.update(entry.raw_ggml_type.unwrap_or(u32::MAX).to_le_bytes());
        let data = checked_slice(bytes, entry.data_offset, entry.data_len, name)?;
        hash_content_bytes(&mut hasher, data);
        if entry.scales_len > 0 {
            let scales = checked_slice(bytes, entry.scales_offset, entry.scales_len, name)?;
            hash_content_bytes(&mut hasher, scales);
        } else {
            hasher.update(0u64.to_le_bytes());
        }
    }
    if !expert_layout.is_empty() {
        hasher.update((expert_layout.len() as u64).to_le_bytes());
        for ((l, e), span) in expert_layout.iter() {
            hasher.update(l.to_le_bytes());
            hasher.update(e.to_le_bytes());
            hasher.update(span.ggml_type.to_le_bytes());
            hasher.update(span.gate_ggml_type.to_le_bytes());
            hasher.update(span.up_ggml_type.to_le_bytes());
            hasher.update(span.down_ggml_type.to_le_bytes());
            let payload = checked_slice(bytes, span.file_offset, span.payload_bytes(), "expert_blob")?;
            hash_content_bytes(&mut hasher, payload);
        }
    }
    if !o1_lookup.is_empty() {
        hasher.update((o1_lookup.len() as u64).to_le_bytes());
        for (kind, tok, span) in o1_lookup.entries_sorted() {
            hasher.update(kind.as_u32().to_le_bytes());
            hasher.update(tok.to_le_bytes());
            hasher.update(span.byte_len.to_le_bytes());
        }
    }
    Ok(hex_encode(&hasher.finalize()))
}

fn compute_source_fingerprint(
    model_dir: &Path,
    store: &SafeTensorsStore,
    tensor_names: &[String],
) -> Result<String, InferError> {
    let mut hasher = Sha256::new();
    hasher.update(b"prism.source_content_fp.v1\0");
    let cfg_path = model_dir.join("config.json");
    if cfg_path.is_file()
        && let Ok(bytes) = std::fs::read(&cfg_path)
    {
        hasher.update(&bytes);
    }
    hasher.update(store.total_bytes().to_le_bytes());
    if let Some(prism) = store.prism_reader() {
        hasher.update(prism.weight_fingerprint().as_bytes());
        return Ok(hex_encode(&hasher.finalize()));
    }

    let mut shard_mmaps: BTreeMap<PathBuf, ReadOnlyMmap> = BTreeMap::new();
    for name in tensor_names {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        if let Some(m) = store.meta(name) {
            for &d in &m.shape {
                hasher.update((d as u64).to_le_bytes());
            }
            hasher.update((m.data_len as u64).to_le_bytes());
            if !m.file_path.as_os_str().is_empty() && m.data_len > 0 {
                if !shard_mmaps.contains_key(&m.file_path)
                    && let Ok(mm) = ReadOnlyMmap::open(&m.file_path)
                {
                    shard_mmaps.insert(m.file_path.clone(), mm);
                }
                if let Some(mm) = shard_mmaps.get(&m.file_path) {
                    let slice = checked_slice(
                        mm.as_slice(),
                        m.data_start,
                        m.data_len as u64,
                        name,
                    )?;
                    hash_content_bytes(&mut hasher, slice);
                }
            } else if store.gguf_store().is_some() {
                if let Some(view) = store.ggml_2d_view(name) {
                    hash_content_bytes(&mut hasher, view.as_bytes());
                } else {
                    let num_elems = m.shape.iter().copied().product::<usize>().min(4096);
                    if num_elems > 0
                        && let Ok(head) = store.read_f32_slice(name, 0, num_elems)
                    {
                        hash_content_bytes(&mut hasher, bytemuck::cast_slice::<f32, u8>(&head));
                    }
                }
            }
        }
    }
    Ok(hex_encode(&hasher.finalize()))
}

fn update_cache_manifest(
    cache_dir: &Path,
    cache_key: &str,
    prism_path: &Path,
    meta: &PrismArtifactMetaJson,
) -> Result<(), InferError> {
    let manifest_path = cache_dir.join("manifest.json");
    let mut manifest = read_cache_manifest(&manifest_path);
    manifest.engine_version = PRISM_ENGINE_VERSION.to_owned();
    manifest.format_version = PRISM_FORMAT_VERSION;
    let file_bytes = std::fs::metadata(prism_path).map_or(0, |m| m.len());
    let file_name = prism_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_owned();
    manifest.entries.insert(
        cache_key.to_owned(),
        PrismManifestEntry {
            file_name,
            file_bytes,
            last_accessed_unix_ms: now_unix_ms(),
            artifact: meta.clone(),
        },
    );
    write_cache_manifest_atomic(&manifest_path, &manifest)
}

fn read_cache_manifest(path: &Path) -> PrismCacheManifest {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice::<PrismCacheManifest>(&b).ok())
        .unwrap_or_default()
}

fn write_cache_manifest_atomic(
    path: &Path,
    manifest: &PrismCacheManifest,
) -> Result<(), InferError> {
    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp = PathBuf::from(format!(
        "{}.tmp.{}.{}",
        path.display(),
        std::process::id(),
        nonce
    ));
    let bytes = serde_json::to_vec_pretty(manifest)?;
    let mut f = File::create(&tmp)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn infer_items_quant_scheme(items: &[PrismWriteTensor<'_>]) -> &'static str {
    for item in items {
        match item {
            PrismWriteTensor::W4Hadamard { .. } => return "w4_hadamard",
            PrismWriteTensor::W8Hadamard { .. } => return "w8_hadamard",
            _ => {}
        }
    }
    "float"
}

pub const fn quant_scheme_name(quant: QuantizationMode) -> &'static str {
    match quant {
        QuantizationMode::Float => "float",
        QuantizationMode::W4Hadamard => "w4_hadamard",
        QuantizationMode::Nvfp4Native => "nvfp4_native",
        QuantizationMode::Auto => "auto",
        QuantizationMode::W8a16 => "w8a16",
        QuantizationMode::W8HadamardAuto => "w8_hadamard",
        QuantizationMode::Fp8Native => "fp8_native",
        QuantizationMode::GgufNative => "gguf_native",
    }
}

const fn expected_prism_pack_scheme(quant: QuantizationMode) -> &'static str {
    match quant {
        QuantizationMode::Float => "float",
        QuantizationMode::W4Hadamard | QuantizationMode::Nvfp4Native => "w4_hadamard",
        QuantizationMode::Auto
        | QuantizationMode::W8a16
        | QuantizationMode::W8HadamardAuto
        | QuantizationMode::Fp8Native => "w8_hadamard",
        QuantizationMode::GgufNative => "gguf_native",
    }
}

const fn align_up(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    h
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn checked_slice<'a>(
    buf: &'a [u8],
    offset: u64,
    len: u64,
    label: &str,
) -> Result<&'a [u8], InferError> {
    let start = usize::try_from(offset).map_err(|_| {
        InferError::InvalidArtifact(format!(".prism offset overflow on '{label}'"))
    })?;
    let length = usize::try_from(len)
        .map_err(|_| InferError::InvalidArtifact(format!(".prism len overflow on '{label}'")))?;
    let end = start.checked_add(length).ok_or_else(|| {
        InferError::InvalidArtifact(format!(".prism range overflow on '{label}'"))
    })?;
    if end > buf.len() {
        return Err(InferError::InvalidArtifact(format!(
            ".prism slice {start}..{end} exceeds file len {} on '{label}'",
            buf.len()
        )));
    }
    Ok(&buf[start..end])
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, QuantizationMode};

    use super::{
        PrismReader, PrismWriteTensor, compute_weight_content_fingerprint, pack_model_dir_to_prism,
        quant_scheme_name, write_prism_v2,
    };

    #[test]
    fn quant_scheme_name_and_prism_pack_metadata_never_mislabel_nvfp4()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::io::Write;

        assert_eq!(
            quant_scheme_name(QuantizationMode::Nvfp4Native),
            "nvfp4_native"
        );
        assert_eq!(quant_scheme_name(QuantizationMode::Fp8Native), "fp8_native");
        assert_eq!(
            quant_scheme_name(QuantizationMode::W4Hadamard),
            "w4_hadamard"
        );

        let tmp = tempfile::tempdir()?;
        let model_dir = tmp.path().join("m");
        std::fs::create_dir_all(&model_dir)?;
        let header = r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[4,32],"data_offsets":[0,512]}}"#;
        let mut st = std::fs::File::create(model_dir.join("model.safetensors"))?;
        st.write_all(&(header.len() as u64).to_le_bytes())?;
        st.write_all(header.as_bytes())?;
        for i in 0..128 {
            st.write_all(&((i as f32) * 0.01).to_le_bytes())?;
        }
        drop(st);

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let out_w4 = tmp.path().join("packed_w4.prism");
        let meta = pack_model_dir_to_prism(
            &dev,
            &model_dir,
            &out_w4,
            QuantizationMode::Nvfp4Native,
        )?;
        // Actually stored W4Hadamard tensors -> metadata must reflect actual stored encoding
        assert_eq!(meta.quant_scheme, "w4_hadamard");
        assert_eq!(
            PrismReader::open(&out_w4)?.metadata().quant_scheme,
            "w4_hadamard"
        );

        // Model with only embeddings (no quantized linear tensors) must report "float", never "w4_hadamard"
        let float_dir = tmp.path().join("m_float");
        std::fs::create_dir_all(&float_dir)?;
        let f_hdr = r#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,32],"data_offsets":[0,512]}}"#;
        let mut fst = std::fs::File::create(float_dir.join("model.safetensors"))?;
        fst.write_all(&(f_hdr.len() as u64).to_le_bytes())?;
        fst.write_all(f_hdr.as_bytes())?;
        for i in 0..128 {
            fst.write_all(&((i as f32) * 0.01).to_le_bytes())?;
        }
        drop(fst);

        let out_float = tmp.path().join("packed_float.prism");
        let float_meta = pack_model_dir_to_prism(
            &dev,
            &float_dir,
            &out_float,
            QuantizationMode::Nvfp4Native,
        )?;
        assert_eq!(float_meta.quant_scheme, "float");
        assert_eq!(
            PrismReader::open(&out_float)?.metadata().quant_scheme,
            "float"
        );
        Ok(())
    }

    #[test]
    fn prism_weight_fingerprint_detects_single_byte_weight_change_at_identical_file_size()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let mut weights_a = vec![1.0f32; 4 * 32];
        let mut weights_b = weights_a.clone();
        // Flip a single weight value while keeping identical tensor count, shape, and file size.
        weights_b[73] += 0.25;

        let path_a = tmp.path().join("model_a.prism");
        let path_b = tmp.path().join("model_b.prism");
        write_prism_v2(
            &path_a,
            &[PrismWriteTensor::F32 {
                name: "model.layers.0.self_attn.q_proj.weight".to_owned(),
                shape: vec![4, 32],
                data: &weights_a,
            }],
        )?;
        write_prism_v2(
            &path_b,
            &[PrismWriteTensor::F32 {
                name: "model.layers.0.self_attn.q_proj.weight".to_owned(),
                shape: vec![4, 32],
                data: &weights_b,
            }],
        )?;

        assert_eq!(
            std::fs::metadata(&path_a)?.len(),
            std::fs::metadata(&path_b)?.len(),
            "test fixture requires identical .prism file sizes"
        );

        let reader_a = PrismReader::open(&path_a)?;
        let reader_b = PrismReader::open(&path_b)?;
        assert_ne!(
            reader_a.weight_fingerprint(),
            reader_b.weight_fingerprint(),
            "weight_fingerprint must change when weight tensor bytes change at identical size"
        );
        assert_ne!(
            reader_a.metadata().source_sha256,
            reader_b.metadata().source_sha256,
            "embedded source_sha256 must also reflect weight tensor content"
        );
        assert_eq!(
            reader_a.weight_fingerprint(),
            compute_weight_content_fingerprint(&path_a)?
        );
        assert_eq!(
            reader_b.weight_fingerprint(),
            compute_weight_content_fingerprint(&path_b)?
        );

        // Also prove 1-byte raw mutation inside the mapped tensor payload changes fingerprint.
        let mut raw_b_mut = std::fs::read(&path_b)?;
        let entry = reader_b
            .entry("model.layers.0.self_attn.q_proj.weight")
            .ok_or("missing tensor entry")?;
        let byte_idx = entry.data_offset as usize + 17;
        raw_b_mut[byte_idx] ^= 0x01;
        let path_b_mut = tmp.path().join("model_b_mut.prism");
        std::fs::write(&path_b_mut, &raw_b_mut)?;
        assert_eq!(
            std::fs::metadata(&path_b)?.len(),
            std::fs::metadata(&path_b_mut)?.len()
        );
        assert_ne!(
            compute_weight_content_fingerprint(&path_b)?,
            compute_weight_content_fingerprint(&path_b_mut)?
        );
        weights_a[0] = 1.0;
        Ok(())
    }

    #[test]
    fn streaming_row_chunked_quantization_is_bit_identical_and_bounded()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::io::Write;

        use crate::loader::safetensors::SafeTensorsStore;

        use super::{
            DEFAULT_GROUP_SIZE, DEFAULT_WHT_BLOCK_SIZE, STREAMING_QUANT_CHUNK_BUDGET_BYTES,
            STREAMING_QUANT_MAX_CHUNK_ROWS, quantize_matrix_w4_hadamard,
            quantize_matrix_w8_hadamard, streaming_quant_chunk_rows,
        };

        // Working F32 chunk buffer must stay strictly <= 16 MiB (and <= 256 rows).
        for in_dim in [32usize, 128, 4096, 8192, 32_768, 131_072] {
            let chunk_rows = streaming_quant_chunk_rows(in_dim);
            assert!(chunk_rows >= 1);
            assert!(chunk_rows <= STREAMING_QUANT_MAX_CHUNK_ROWS);
            assert!(
                chunk_rows * in_dim * std::mem::size_of::<f32>()
                    <= STREAMING_QUANT_CHUNK_BUDGET_BYTES
            );
        }

        // 600 rows exercises 3 chunks (256 + 256 + 88); two tensors test WHT=128 and WHT=32.
        let tmp = tempfile::tempdir()?;
        let model_dir = tmp.path().join("chunked_model");
        std::fs::create_dir_all(&model_dir)?;

        let out_a = 600usize;
        let in_a = 128usize;
        let out_b = 300usize;
        let in_b = 96usize;
        let bytes_a = out_a * in_a * 4;
        let bytes_b = out_b * in_b * 4;
        let header = format!(
            "{{\"model.layers.0.self_attn.q_proj.weight\":{{\"dtype\":\"F32\",\"shape\":[{out_a},{in_a}],\"data_offsets\":[0,{bytes_a}]}},\"model.layers.0.mlp.down_proj.weight\":{{\"dtype\":\"F32\",\"shape\":[{out_b},{in_b}],\"data_offsets\":[{bytes_a},{}]}}}}",
            bytes_a + bytes_b
        );
        let mut st = std::fs::File::create(model_dir.join("model.safetensors"))?;
        st.write_all(&(header.len() as u64).to_le_bytes())?;
        st.write_all(header.as_bytes())?;
        for r in 0..out_a {
            for c in 0..in_a {
                let val = (((r * 131 + c * 17) % 251) as f32 - 125.0) * 0.037;
                st.write_all(&val.to_le_bytes())?;
            }
        }
        for r in 0..out_b {
            for c in 0..in_b {
                let val = (((r * 97 + c * 29) % 199) as f32 - 99.0) * 0.051;
                st.write_all(&val.to_le_bytes())?;
            }
        }
        drop(st);

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let store = SafeTensorsStore::open_dir(&model_dir)?;
        let (_, full_a) = store.read_f32("model.layers.0.self_attn.q_proj.weight")?;
        let (_, full_b) = store.read_f32("model.layers.0.mlp.down_proj.weight")?;

        // W8 bit-identical check
        let prism_w8 = tmp.path().join("stream_w8.prism");
        pack_model_dir_to_prism(&dev, &model_dir, &prism_w8, QuantizationMode::W8HadamardAuto)?;
        let r8 = PrismReader::open(&prism_w8)?;
        for (tname, full, out_d, in_d) in [
            ("model.layers.0.self_attn.q_proj.weight", &full_a, out_a, in_a),
            ("model.layers.0.mlp.down_proj.weight", &full_b, out_b, in_b),
        ] {
            let expected = quantize_matrix_w8_hadamard(
                &dev,
                out_d,
                in_d,
                full,
                DEFAULT_GROUP_SIZE,
                DEFAULT_WHT_BLOCK_SIZE,
            )?;
            let actual = r8.read_w8_matrix(tname)?;
            assert_eq!(actual.wht_block_size, expected.wht_block_size);
            assert_eq!(actual.group_size, expected.group_size);
            assert_eq!(actual.weights_q8, expected.weights_q8);
            let actual_bits: Vec<u32> = actual.scales.iter().map(|v| v.to_bits()).collect();
            let expected_bits: Vec<u32> = expected.scales.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits);
        }

        // W4 bit-identical check
        let prism_w4 = tmp.path().join("stream_w4.prism");
        pack_model_dir_to_prism(&dev, &model_dir, &prism_w4, QuantizationMode::W4Hadamard)?;
        let r4 = PrismReader::open(&prism_w4)?;
        for (tname, full, out_d, in_d) in [
            ("model.layers.0.self_attn.q_proj.weight", &full_a, out_a, in_a),
            ("model.layers.0.mlp.down_proj.weight", &full_b, out_b, in_b),
        ] {
            let expected = quantize_matrix_w4_hadamard(
                &dev,
                out_d,
                in_d,
                full,
                DEFAULT_GROUP_SIZE,
                DEFAULT_WHT_BLOCK_SIZE,
            )?;
            let actual = r4.read_w4_matrix(tname)?;
            assert_eq!(actual.wht_block_size, expected.wht_block_size);
            assert_eq!(actual.group_size, expected.group_size);
            assert_eq!(actual.weights_q4_packed, expected.weights_q4_packed);
            let actual_bits: Vec<u32> = actual.scales.iter().map(|v| v.to_bits()).collect();
            let expected_bits: Vec<u32> = expected.scales.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits);
        }
        Ok(())
    }

    #[test]
    fn pack_model_dir_to_prism_forbids_gguf_checkpoints() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let gguf_dir = tmp.path().join("gguf_model");
        std::fs::create_dir_all(&gguf_dir)?;
        std::fs::write(gguf_dir.join("model-Q4_K_M.gguf"), b"GGUF")?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let out_prism = tmp.path().join("forbidden.prism");
        let err = pack_model_dir_to_prism(
            &dev,
            &gguf_dir,
            &out_prism,
            QuantizationMode::W8HadamardAuto,
        )
        .err()
        .ok_or("packing GGUF to .prism must fail fast")?;
        assert!(
            err.to_string().contains(".prism is reserved exclusively for Safetensors"),
            "unexpected error: {err}"
        );
        assert!(!out_prism.exists());

        let cache_dir = tmp.path().join("cache");
        let cache_err = super::ensure_or_pack_prism_cache(
            &dev,
            &gguf_dir,
            &cache_dir,
            10,
            QuantizationMode::Auto,
        )
        .err()
        .ok_or("ensure_or_pack_prism_cache on GGUF must fail fast")?;
        assert!(
            cache_err
                .to_string()
                .contains(".prism is reserved exclusively for Safetensors"),
            "unexpected cache error: {cache_err}"
        );
        Ok(())
    }
}
