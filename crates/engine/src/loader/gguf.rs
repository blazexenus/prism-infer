//! L2 Zero-Copy Read-Only GGUF v2/v3 Reader & Dequantizer (single-file and multi-shard).
//!
//! Parses standard GGUF binary files via `prism_hal::ReadOnlyMmap` (100% safe Rust),
//! extracts architecture metadata (`general.architecture`, layer/head/expert counts, RoPE,
//! embedded tokenizer tokens/merges), and dequantizes all 25 GGML tensor formats (`F32`, `F16`,
//! `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
//! `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `IQ1_M`,
//! `TQ1_0`, `TQ2_0`, `MXFP4`) into `Vec<f32>`.

mod dequant;
pub(crate) mod mapper;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use prism_hal::{GgmlQuantKind, ReadOnlyMmap};
use rayon::prelude::*;

use crate::error::InferError;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_GGUF_ALIGNMENT: usize = 32;

/// Subset of GGML tensor element types natively supported for read/dequantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    Iq1M,
    Bf16,
    Tq10,
    Tq20,
    Mxfp4,
    Other(u32),
}

impl GgmlType {
    #[must_use]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            34 => Self::Tq10,
            35 => Self::Tq20,
            39 => Self::Mxfp4,
            other => Self::Other(other),
        }
    }

    /// Returns `(block_elements, block_bytes)` for supported quantization types.
    #[must_use]
    pub const fn block_layout(self) -> Option<(usize, usize)> {
        match self.to_hal_quant_kind() {
            Some(kind) => Some((kind.block_elems(), kind.block_bytes())),
            None => None,
        }
    }

    /// Maps a GGML quantized/half tensor type to a direct HAL zero-double-quantization kernel kind.
    #[must_use]
    pub const fn to_hal_quant_kind(self) -> Option<GgmlQuantKind> {
        match self {
            Self::F32 => Some(GgmlQuantKind::F32),
            Self::F16 => Some(GgmlQuantKind::F16),
            Self::Bf16 => Some(GgmlQuantKind::Bf16),
            Self::Q4_0 => Some(GgmlQuantKind::Q40),
            Self::Q4_1 => Some(GgmlQuantKind::Q41),
            Self::Q5_0 => Some(GgmlQuantKind::Q50),
            Self::Q5_1 => Some(GgmlQuantKind::Q51),
            Self::Q8_0 => Some(GgmlQuantKind::Q80),
            Self::Q2K => Some(GgmlQuantKind::Q2K),
            Self::Q3K => Some(GgmlQuantKind::Q3K),
            Self::Q4K => Some(GgmlQuantKind::Q4K),
            Self::Q5K => Some(GgmlQuantKind::Q5K),
            Self::Q6K => Some(GgmlQuantKind::Q6K),
            Self::Iq2Xxs => Some(GgmlQuantKind::Iq2Xxs),
            Self::Iq2Xs => Some(GgmlQuantKind::Iq2Xs),
            Self::Iq3Xxs => Some(GgmlQuantKind::Iq3Xxs),
            Self::Iq1S => Some(GgmlQuantKind::Iq1S),
            Self::Iq4Nl => Some(GgmlQuantKind::Iq4Nl),
            Self::Iq3S => Some(GgmlQuantKind::Iq3S),
            Self::Iq2S => Some(GgmlQuantKind::Iq2S),
            Self::Iq4Xs => Some(GgmlQuantKind::Iq4Xs),
            Self::Iq1M => Some(GgmlQuantKind::Iq1M),
            Self::Tq10 => Some(GgmlQuantKind::Tq10),
            Self::Tq20 => Some(GgmlQuantKind::Tq20),
            Self::Mxfp4 => Some(GgmlQuantKind::Mxfp4),
            Self::Other(_) => None,
        }
    }
}

/// Scalar or small-array GGUF metadata value (large arrays are summarized as `ArrayLen`).
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    U32Array(Vec<u32>),
    I64Array(Vec<i64>),
    BoolArray(Vec<bool>),
    ArrayLen(usize),
}

impl GgufValue {
    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U32(v) => Some(*v as usize),
            Self::I32(v) if *v >= 0 => Some(*v as usize),
            Self::U64(v) => usize::try_from(*v).ok(),
            Self::I64(v) if *v >= 0 => usize::try_from(*v).ok(),
            Self::U32Array(arr) => arr.first().map(|&v| v as usize),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            Self::U32Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64_vec(&self) -> Option<Vec<i64>> {
        match self {
            Self::I64Array(arr) => Some(arr.clone()),
            Self::U32Array(arr) => Some(arr.iter().map(|&v| i64::from(v)).collect()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool_slice(&self) -> Option<&[bool]> {
        match self {
            Self::BoolArray(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorMeta {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub rel_offset: u64,
    pub shard_idx: usize,
}

impl GgufTensorMeta {
    #[must_use]
    pub fn num_elements(&self) -> usize {
        self.dims.iter().copied().product::<usize>()
    }

    /// Returns shape in HuggingFace row-major order (reversed from GGUF column-major `ne0, ne1, ...`).
    #[must_use]
    pub fn hf_shape(&self) -> Vec<usize> {
        let mut s = self.dims.clone();
        s.reverse();
        s
    }
}

struct GgufShard {
    data_start: usize,
    mmap: Arc<ReadOnlyMmap>,
}

/// Zero-copy 2D quantized/half GGML tensor view backed by `Arc<ReadOnlyMmap>` (no F32/W8 re-quantization).
#[derive(Debug, Clone)]
pub struct GgmlRawView {
    pub kind: GgmlQuantKind,
    pub out_dim: usize,
    pub in_dim: usize,
    pub mmap: Arc<ReadOnlyMmap>,
    pub byte_offset: usize,
    pub byte_len: usize,
}

impl GgmlRawView {
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
            &self.mmap.as_slice()[self.byte_offset..self.byte_offset + self.byte_len]
        }
    
        /// Advises the OS kernel (`MADV_DONTNEED`) to release mapped pages backing this view.
        pub fn advise_dontneed(&self) {
            self.mmap.advise_dontneed(self.byte_offset, self.byte_len);
        }

    /// Returns a zero-copy row-range subview `[start_row..start_row + num_rows)` of this 2D tensor.
    #[must_use]
    pub fn slice_rows(&self, start_row: usize, num_rows: usize) -> Option<Self> {
        let end_row = start_row.checked_add(num_rows)?;
        if end_row > self.out_dim || num_rows == 0 {
            return None;
        }
        let row_bytes = self.kind.row_bytes(self.in_dim).ok()?;
        let rel_off = start_row.checked_mul(row_bytes)?;
        let byte_len = num_rows.checked_mul(row_bytes)?;
        if rel_off.checked_add(byte_len)? > self.byte_len {
            return None;
        }
        Some(Self {
            kind: self.kind,
            out_dim: num_rows,
            in_dim: self.in_dim,
            mmap: Arc::clone(&self.mmap),
            byte_offset: self.byte_offset.checked_add(rel_off)?,
            byte_len,
        })
    }
}

/// Architecture summary extracted from GGUF KV metadata.
#[derive(Debug, Clone)]
pub struct GgufArchSummary {
    pub architecture: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub context_length: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
}

/// File-backed byte-range descriptor for one 3D MoE expert slice inside a GGUF shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufExpertShardSpan {
    pub shard_path: PathBuf,
    pub file_offset: u64,
    pub byte_len: usize,
    pub quant_kind: GgmlQuantKind,
    pub out_dim: usize,
    pub in_dim: usize,
}

struct Resolved3dExpert {
    shard_idx: usize,
    file_offset: u64,
    byte_len: usize,
    quant_kind: GgmlQuantKind,
    out_dim: usize,
    in_dim: usize,
}

/// Zero-copy read-only GGUF v2/v3 store (supports single `.gguf` and multi-shard directories).
pub struct GgufStore {
    pub version: u32,
    pub alignment: usize,
    pub data_start: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorMeta>,
    pub tokenizer_tokens: Vec<String>,
    pub tokenizer_merges: Vec<String>,
    pub tokenizer_scores: Vec<f32>,
    pub tokenizer_token_types: Vec<i32>,
    shard_paths: Vec<PathBuf>,
    shards: Vec<GgufShard>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], InferError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| InferError::InvalidArtifact("GGUF cursor overflow".to_owned()))?;
        if end > self.buf.len() {
            return Err(InferError::InvalidArtifact(format!(
                "GGUF truncated at offset {} (need {n} bytes, len {})",
                self.pos,
                self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, InferError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, InferError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, InferError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, InferError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, InferError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn i64(&mut self) -> Result<i64, InferError> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn f32(&mut self) -> Result<f32, InferError> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64, InferError> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String, InferError> {
        let len = usize::try_from(self.u64()?)
            .map_err(|_| InferError::InvalidArtifact("GGUF string length overflow".to_owned()))?;
        let raw = self.take(len)?;
        String::from_utf8(raw.to_vec())
            .map_err(|e| InferError::InvalidArtifact(format!("GGUF invalid utf-8 string: {e}")))
    }

    fn skip_value(&mut self, vtype: u32) -> Result<(), InferError> {
        match vtype {
            0 | 1 | 7 => {
                let _ = self.u8()?;
            }
            2 | 3 => {
                let _ = self.u16()?;
            }
            4..=6 => {
                let _ = self.u32()?;
            }
            8 => {
                let len = usize::try_from(self.u64()?)
                    .map_err(|_| InferError::InvalidArtifact("GGUF string len overflow".to_owned()))?;
                let _ = self.take(len)?;
            }
            9 => {
                let elem_type = self.u32()?;
                let count = usize::try_from(self.u64()?)
                    .map_err(|_| InferError::InvalidArtifact("GGUF array len overflow".to_owned()))?;
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            10..=12 => {
                let _ = self.u64()?;
            }
            other => {
                return Err(InferError::InvalidArtifact(format!(
                    "unsupported GGUF metadata value type {other}"
                )));
            }
        }
        Ok(())
    }

    fn value_for_key(
        &mut self,
        key: &str,
        vtype: u32,
        tok_tokens: &mut Vec<String>,
        tok_merges: &mut Vec<String>,
        tok_scores: &mut Vec<f32>,
        tok_types: &mut Vec<i32>,
    ) -> Result<GgufValue, InferError> {
        if vtype == 9 && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") {
            let elem_type = self.u32()?;
            let count = usize::try_from(self.u64()?)
                .map_err(|_| InferError::InvalidArtifact("GGUF array len overflow".to_owned()))?;
            if elem_type == 8 {
                let dst = if key == "tokenizer.ggml.tokens" {
                    tok_tokens
                } else {
                    tok_merges
                };
                if dst.is_empty() {
                    dst.reserve(count);
                    for _ in 0..count {
                        dst.push(self.string()?);
                    }
                } else {
                    for _ in 0..count {
                        self.skip_value(elem_type)?;
                    }
                }
            } else {
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            return Ok(GgufValue::ArrayLen(count));
        }
        if vtype == 9 && key == "tokenizer.ggml.scores" {
            let elem_type = self.u32()?;
            let count = usize::try_from(self.u64()?)
                .map_err(|_| InferError::InvalidArtifact("GGUF scores len overflow".to_owned()))?;
            if tok_scores.is_empty() && matches!(elem_type, 6 | 12) {
                tok_scores.reserve(count);
                for _ in 0..count {
                    let s = if elem_type == 6 {
                        self.f32()?
                    } else {
                        self.f64()? as f32
                    };
                    tok_scores.push(s);
                }
            } else {
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            return Ok(GgufValue::ArrayLen(count));
        }
        if vtype == 9 && key == "tokenizer.ggml.token_type" {
            let elem_type = self.u32()?;
            let count = usize::try_from(self.u64()?)
                .map_err(|_| InferError::InvalidArtifact("GGUF token_type len overflow".to_owned()))?;
            if tok_types.is_empty() && matches!(elem_type, 4 | 5) {
                tok_types.reserve(count);
                for _ in 0..count {
                    let t = if elem_type == 4 {
                        i32::try_from(self.u32()?).unwrap_or(1)
                    } else {
                        self.i32()?
                    };
                    tok_types.push(t);
                }
            } else {
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            return Ok(GgufValue::ArrayLen(count));
        }
        self.value(vtype)
    }

    fn value(&mut self, vtype: u32) -> Result<GgufValue, InferError> {
        Ok(match vtype {
            0 => GgufValue::U32(u32::from(self.u8()?)),
            1 => GgufValue::I32(i32::from(self.u8()? as i8)),
            2 => GgufValue::U32(u32::from(self.u16()?)),
            3 => GgufValue::I32(i32::from(self.u16()? as i16)),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.i32()?),
            6 => GgufValue::F32(self.f32()?),
            7 => GgufValue::Bool(self.u8()? != 0),
            8 => GgufValue::String(self.string()?),
            9 => {
                let elem_type = self.u32()?;
                let count = usize::try_from(self.u64()?)
                    .map_err(|_| InferError::InvalidArtifact("GGUF array len overflow".to_owned()))?;
                if count <= 256 && matches!(elem_type, 4 | 5 | 7 | 10 | 11) {
                    if elem_type == 7 {
                        let mut arr = Vec::with_capacity(count);
                        for _ in 0..count {
                            arr.push(self.u8()? != 0);
                        }
                        return Ok(GgufValue::BoolArray(arr));
                    }
                    if matches!(elem_type, 10 | 11) {
                        let mut arr = Vec::with_capacity(count);
                        for _ in 0..count {
                            let v = if elem_type == 11 {
                                self.i64()?
                            } else {
                                i64::try_from(self.u64()?).unwrap_or(i64::MAX)
                            };
                            arr.push(v);
                        }
                        return Ok(GgufValue::I64Array(arr));
                    }
                    let mut arr = Vec::with_capacity(count);
                    for _ in 0..count {
                        let v = if elem_type == 4 {
                            self.u32()?
                        } else {
                            u32::try_from(self.i32()?.max(0)).unwrap_or(0)
                        };
                        arr.push(v);
                    }
                    return Ok(GgufValue::U32Array(arr));
                }
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
                GgufValue::ArrayLen(count)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.i64()?),
            12 => GgufValue::F64(self.f64()?),
            other => {
                return Err(InferError::InvalidArtifact(format!(
                    "unsupported GGUF metadata value type {other}"
                )));
            }
        })
    }
}

impl GgufStore {
    /// Opens a single GGUF file or merges all primary `.gguf` shards (plus sibling `mmproj*.gguf`
    /// or `*-mmproj.gguf` multimodal projectors) in a directory.
    pub fn open_dir_or_file(path: &Path) -> Result<Self, InferError> {
        if path.is_file() {
            return Self::open(path);
        }
        let mut shard_paths = collect_primary_gguf_shards(path)?;
        shard_paths.extend(collect_mmproj_gguf_files(path)?);
        Self::open_shards(&shard_paths)
    }

    /// Opens a GGUF v2/v3 file using zero-copy read-only `mmap`.
    pub fn open(path: &Path) -> Result<Self, InferError> {
        Self::open_shards(&[path.to_path_buf()])
    }

    /// Opens and merges one or more GGUF v2/v3 shard files.
    pub fn open_shards(paths: &[PathBuf]) -> Result<Self, InferError> {
        if paths.is_empty() {
            return Err(InferError::InvalidArtifact(
                "no GGUF shard files provided".to_owned(),
            ));
        }
        let mut version = 0u32;
        let mut alignment = DEFAULT_GGUF_ALIGNMENT;
        let mut first_data_start = 0usize;
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();
        let mut tokenizer_tokens = Vec::new();
        let mut tokenizer_merges = Vec::new();
        let mut tokenizer_scores = Vec::new();
        let mut tokenizer_token_types = Vec::new();
        let mut shards = Vec::with_capacity(paths.len());

        for (shard_idx, path) in paths.iter().enumerate() {
            let mmap = Arc::new(ReadOnlyMmap::open(path)?);
            let mut cur = Cursor::new(mmap.as_slice());

            let magic = cur.take(4)?;
            if magic != GGUF_MAGIC {
                return Err(InferError::InvalidArtifact(format!(
                    "invalid GGUF magic in {}",
                    path.display()
                )));
            }
            let shard_ver = cur.u32()?;
            if shard_ver != 2 && shard_ver != 3 {
                return Err(InferError::InvalidArtifact(format!(
                    "unsupported GGUF version {shard_ver} (expected 2 or 3)"
                )));
            }
            if shard_idx == 0 {
                version = shard_ver;
            }
            let tensor_count = usize::try_from(cur.u64()?)
                .map_err(|_| InferError::InvalidArtifact("GGUF tensor_count overflow".to_owned()))?;
            let kv_count = usize::try_from(cur.u64()?)
                .map_err(|_| InferError::InvalidArtifact("GGUF kv_count overflow".to_owned()))?;

            let mut shard_align = DEFAULT_GGUF_ALIGNMENT;
            for _ in 0..kv_count {
                let key = cur.string()?;
                let vtype = cur.u32()?;
                let val = cur.value_for_key(
                    &key,
                    vtype,
                    &mut tokenizer_tokens,
                    &mut tokenizer_merges,
                    &mut tokenizer_scores,
                    &mut tokenizer_token_types,
                )?;
                if key == "general.alignment"
                    && let Some(a) = val.as_usize()
                    && a > 0
                    && a.is_power_of_two()
                {
                    shard_align = a;
                }
                metadata.entry(key).or_insert(val);
            }
            if shard_idx == 0 {
                alignment = shard_align;
            }

            for _ in 0..tensor_count {
                let name = cur.string()?;
                let n_dims = cur.u32()? as usize;
                let mut dims = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    let d = usize::try_from(cur.u64()?)
                        .map_err(|_| InferError::InvalidArtifact("GGUF dim overflow".to_owned()))?;
                    dims.push(d);
                }
                let ggml_type = GgmlType::from_u32(cur.u32()?);
                let rel_offset = cur.u64()?;
                tensors.insert(
                    name.clone(),
                    GgufTensorMeta {
                        name,
                        dims,
                        ggml_type,
                        rel_offset,
                        shard_idx,
                    },
                );
            }

            let data_start = (cur.pos + shard_align - 1) & !(shard_align - 1);
            if shard_idx == 0 {
                first_data_start = data_start;
            }
            shards.push(GgufShard { data_start, mmap });
        }

        Ok(Self {
            version,
            alignment,
            data_start: first_data_start,
            metadata,
            tensors,
            tokenizer_tokens,
            tokenizer_merges,
            tokenizer_scores,
            tokenizer_token_types,
            shard_paths: paths.to_vec(),
            shards,
        })
    }

    /// Resolves either a native GGUF tensor name or a HuggingFace tensor name via `mapper`.
    #[must_use]
    pub fn resolve_name<'a>(&'a self, name: &str) -> Option<&'a str> {
        if let Some((k, _)) = self.tensors.get_key_value(name) {
            return Some(k.as_str());
        }
        // Gemma-2/3/4 dual-norm guard: only map `pre_feedforward_layernorm.weight` -> `blk.{i}.ffn_norm.weight`
        // when the layer also has `blk.{i}.post_attention_norm.weight`, preventing Qwen/Llama/Mistral from
        // mistakenly applying `ffn_norm` twice as both `attn_post_norm` and `post_attn_norm`.
        let stripped = name
            .strip_prefix("model.language_model.")
            .or_else(|| name.strip_prefix("model."))
            .unwrap_or(name);
        if let Some(rest) = stripped.strip_prefix("layers.")
            && let Some((idx_str, "pre_feedforward_layernorm.weight")) = rest.split_once('.')
        {
            let post_attn_key = format!("blk.{idx_str}.post_attention_norm.weight");
            if self.tensors.contains_key(&post_attn_key) {
                let ffn_key = format!("blk.{idx_str}.ffn_norm.weight");
                if let Some((k, _)) = self.tensors.get_key_value(&ffn_key) {
                    return Some(k.as_str());
                }
            }
            return None;
        }
        for cand in mapper::hf_to_gguf_candidates(name) {
            if let Some((k, _)) = self.tensors.get_key_value(&cand) {
                return Some(k.as_str());
            }
        }
        None
    }

    /// Returns the ordered list of backing shard file paths opened by this store.
    #[must_use]
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.mmap.as_slice().len() as u64)
            .sum()
    }

    #[must_use]
    pub fn arch_summary(&self) -> Option<GgufArchSummary> {
        let arch = self.metadata.get("general.architecture")?.as_str()?.to_owned();
        let get_u = |suffix: &str| -> Option<usize> {
            self.metadata.get(&format!("{arch}.{suffix}")).and_then(GgufValue::as_usize)
        };
        let get_f = |suffix: &str| -> Option<f32> {
            self.metadata.get(&format!("{arch}.{suffix}")).and_then(GgufValue::as_f32)
        };
        let num_heads = get_u("attention.head_count")?;
        Some(GgufArchSummary {
            architecture: arch.clone(),
            num_layers: get_u("block_count")?,
            hidden_size: get_u("embedding_length")?,
            intermediate_size: get_u("feed_forward_length").unwrap_or(0),
            num_heads,
            num_kv_heads: get_u("attention.head_count_kv").unwrap_or(num_heads),
            context_length: get_u("context_length").unwrap_or(4096),
            rope_theta: get_f("rope.freq_base").unwrap_or(10_000.0),
            rms_norm_eps: get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            num_experts: get_u("expert_count").unwrap_or(0),
            num_experts_per_tok: get_u("expert_used_count").unwrap_or(0),
        })
    }

    /// Reads and dequantizes tensor `name` into `Vec<f32>` (preserving raw GGUF dims order).
    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), InferError> {
            let resolved = self
                .resolve_name(name)
                .ok_or_else(|| InferError::InvalidArtifact(format!("missing GGUF tensor '{name}'")))?;
            let meta = &self.tensors[resolved];
            let (blk_elems, blk_bytes) = meta.ggml_type.block_layout().ok_or_else(|| {
                InferError::UnsupportedArchitecture(format!(
                    "unsupported GGML tensor type {:?} for '{resolved}'",
                    meta.ggml_type
                ))
            })?;
            let n_elems = meta.num_elements();
            if !n_elems.is_multiple_of(blk_elems) {
                return Err(InferError::InvalidArtifact(format!(
                    "GGUF tensor '{resolved}' element count {n_elems} not divisible by block size {blk_elems}"
                )));
            }
            let n_blocks = n_elems / blk_elems;
            let byte_len = n_blocks * blk_bytes;
            let shard = &self.shards[meta.shard_idx];
            let start = shard
                .data_start
                .checked_add(usize::try_from(meta.rel_offset).map_err(|_| {
                    InferError::InvalidArtifact(format!("GGUF offset overflow for '{resolved}'"))
                })?)
                .ok_or_else(|| InferError::InvalidArtifact(format!("GGUF start overflow for '{resolved}'")))?;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| InferError::InvalidArtifact(format!("GGUF end overflow for '{resolved}'")))?;
            let slice = shard.mmap.as_slice();
            if end > slice.len() {
                return Err(InferError::InvalidArtifact(format!(
                    "GGUF tensor '{resolved}' range {start}..{end} exceeds file len {}",
                    slice.len()
                )));
            }
            let raw = &slice[start..end];
            let mut out = vec![0.0f32; n_elems];
            let cols = meta.dims.first().copied().unwrap_or(0);
            let rows = if meta.dims.len() >= 2 && cols > 0 {
                n_elems / cols
            } else {
                1
            };
            if rows >= 256 && cols > 0 && cols.is_multiple_of(blk_elems) {
                let row_bytes = (cols / blk_elems) * blk_bytes;
                let ggml_type = meta.ggml_type;
                out.par_chunks_mut(cols)
                    .enumerate()
                    .try_for_each(|(r, dst_row)| {
                        let row_raw = &raw[r * row_bytes..(r + 1) * row_bytes];
                        dequant::dequantize_blocks(ggml_type, row_raw, dst_row)
                    })?;
            } else {
                dequant::dequantize_blocks(meta.ggml_type, raw, &mut out)?;
            }
            Ok((meta.dims.clone(), out))
        }

    /// Reads and dequantizes a contiguous element slice `[elem_offset .. elem_offset + elem_count]`
    /// directly from the mmap'd GGUF block range (zero redundant dequantization for 3D MoE experts).
    pub fn read_f32_slice(
        &self,
        name: &str,
        elem_offset: usize,
        elem_count: usize,
    ) -> Result<Vec<f32>, InferError> {
        let resolved = self
            .resolve_name(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing GGUF tensor '{name}'")))?;
        let meta = &self.tensors[resolved];
        let (blk_elems, blk_bytes) = meta.ggml_type.block_layout().ok_or_else(|| {
            InferError::UnsupportedArchitecture(format!(
                "unsupported GGML tensor type {:?} for '{resolved}'",
                meta.ggml_type
            ))
        })?;
        let n_elems = meta.num_elements();
        let end_elem = elem_offset.checked_add(elem_count).ok_or_else(|| {
            InferError::InvalidArtifact(format!("GGUF slice range overflow for '{resolved}'"))
        })?;
        if end_elem > n_elems {
            return Err(InferError::InvalidArtifact(format!(
                "GGUF slice [{elem_offset}..{end_elem}] out of bounds ({n_elems}) for '{resolved}'"
            )));
        }
        let first_blk = elem_offset / blk_elems;
        let last_blk_excl = end_elem.div_ceil(blk_elems);
        let span_blks = last_blk_excl.saturating_sub(first_blk);
        let shard = &self.shards[meta.shard_idx];
        let byte_off = first_blk * blk_bytes;
        let byte_len = span_blks * blk_bytes;
        let start = shard
            .data_start
            .checked_add(usize::try_from(meta.rel_offset).map_err(|_| {
                InferError::InvalidArtifact(format!("GGUF offset overflow for '{resolved}'"))
            })?)
            .and_then(|b| b.checked_add(byte_off))
            .ok_or_else(|| {
                InferError::InvalidArtifact(format!("GGUF slice start overflow for '{resolved}'"))
            })?;
        let end = start.checked_add(byte_len).ok_or_else(|| {
            InferError::InvalidArtifact(format!("GGUF slice end overflow for '{resolved}'"))
        })?;
        let slice = shard.mmap.as_slice();
        if end > slice.len() {
            return Err(InferError::InvalidArtifact(format!(
                "GGUF tensor '{resolved}' slice {start}..{end} exceeds file len {}",
                slice.len()
            )));
        }
        if elem_offset.is_multiple_of(blk_elems) && elem_count.is_multiple_of(blk_elems) {
            let mut out = vec![0.0f32; elem_count];
            dequant::dequantize_blocks(meta.ggml_type, &slice[start..end], &mut out)?;
            return Ok(out);
        }
        let mut span_f32 = vec![0.0f32; span_blks * blk_elems];
        dequant::dequantize_blocks(meta.ggml_type, &slice[start..end], &mut span_f32)?;
        let local_start = elem_offset - first_blk * blk_elems;
        Ok(span_f32[local_start..local_start + elem_count].to_vec())
    }

    /// Returns a zero-copy `GgmlRawView` for a 2D quantized/half matrix so L4 can execute
    /// GGML block GEMV/GEMM directly without dequantizing to F32 or double-quantizing to W8/W4.
    #[must_use]
    pub fn raw_2d_view(&self, name: &str) -> Option<GgmlRawView> {
        let resolved = self.resolve_name(name)?;
        let meta = self.tensors.get(resolved)?;
        if meta.dims.len() != 2 {
            return None;
        }
        let kind = meta.ggml_type.to_hal_quant_kind()?;
        let (blk_elems, blk_bytes) = meta.ggml_type.block_layout()?;
        let in_dim = meta.dims[0];
        let out_dim = meta.dims[1];
        if in_dim == 0 || out_dim == 0 || !in_dim.is_multiple_of(blk_elems) {
            return None;
        }
        let row_bytes = (in_dim / blk_elems).checked_mul(blk_bytes)?;
        let byte_len = out_dim.checked_mul(row_bytes)?;
        let shard = self.shards.get(meta.shard_idx)?;
        let byte_offset = shard
            .data_start
            .checked_add(usize::try_from(meta.rel_offset).ok()?)?;
        let end = byte_offset.checked_add(byte_len)?;
        if end > shard.mmap.len() {
            return None;
        }
        Some(GgmlRawView {
            kind,
            out_dim,
            in_dim,
            mmap: Arc::clone(&shard.mmap),
            byte_offset,
            byte_len,
        })
    }

    /// Returns a zero-copy raw byte slice and raw GGML type ID for a 2D tensor `[in_dim, out_dim]`
    /// (e.g. for attaching a GPU-resident side lookup table without host dequantization).
    #[must_use]
    pub fn raw_2d_bytes(&self, name: &str) -> Option<(&[u8], u32)> {
        let resolved = self.resolve_name(name)?;
        let meta = self.tensors.get(resolved)?;
        if meta.dims.len() != 2 {
            return None;
        }
        let kind = meta.ggml_type.to_hal_quant_kind()?;
        let (blk_elems, blk_bytes) = (kind.block_elems(), kind.block_bytes());
        let in_dim = meta.dims[0];
        let out_dim = meta.dims[1];
        if in_dim == 0 || out_dim == 0 || !in_dim.is_multiple_of(blk_elems) {
            return None;
        }
        let row_bytes = (in_dim / blk_elems).checked_mul(blk_bytes)?;
        let byte_len = out_dim.checked_mul(row_bytes)?;
        let shard = self.shards.get(meta.shard_idx)?;
        let byte_offset = shard
            .data_start
            .checked_add(usize::try_from(meta.rel_offset).ok()?)?;
        let end = byte_offset.checked_add(byte_len)?;
        let slice = shard.mmap.as_slice();
        if end > slice.len() {
            return None;
        }
        Some((&slice[byte_offset..end], kind.ggml_type_id()))
    }

    /// Advises the OS kernel (`MADV_DONTNEED`) to release mapped pages for all GGUF shards.
    pub fn advise_dontneed_all(&self) {
        for shard in &self.shards {
            shard.mmap.advise_dontneed_all();
        }
    }

    /// Advises the OS kernel (`MADV_DONTNEED`) to release mapped pages for tensor `name`.
    pub fn advise_dontneed_tensor(&self, name: &str) {
        let Some(resolved) = self.resolve_name(name) else {
            return;
        };
        let Some(meta) = self.tensors.get(resolved) else {
            return;
        };
        let Some((blk_elems, blk_bytes)) = meta.ggml_type.block_layout() else {
            return;
        };
        let n_elems = meta.num_elements();
        if !n_elems.is_multiple_of(blk_elems) {
            return;
        }
        let byte_len = (n_elems / blk_elems).saturating_mul(blk_bytes);
        if let Some(shard) = self.shards.get(meta.shard_idx)
            && let Ok(rel) = usize::try_from(meta.rel_offset)
            && let Some(start) = shard.data_start.checked_add(rel)
        {
            shard.mmap.advise_dontneed(start, byte_len);
        }
    }

    /// Reads and dequantizes a single row (`row_idx`) of a 2D tensor without materializing the full matrix.
    pub fn read_row_f32(&self, name: &str, row_idx: usize, out: &mut [f32]) -> Result<(), InferError> {
        let resolved = self
            .resolve_name(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing GGUF tensor '{name}'")))?;
        let meta = &self.tensors[resolved];
        let cols = meta.dims.first().copied().unwrap_or(0);
        let rows = meta.dims.get(1).copied().unwrap_or(1);
        if row_idx >= rows || out.len() != cols {
            return Err(InferError::InvalidArtifact(format!(
                "GGUF row read out of bounds for '{resolved}': row={row_idx}/{rows}, out_len={}/{cols}",
                out.len()
            )));
        }
        let (blk_elems, blk_bytes) = meta.ggml_type.block_layout().ok_or_else(|| {
            InferError::UnsupportedArchitecture(format!(
                "unsupported GGML tensor type {:?} for '{resolved}'",
                meta.ggml_type
            ))
        })?;
        if !cols.is_multiple_of(blk_elems) {
            return Err(InferError::InvalidArtifact(format!(
                "GGUF row width {cols} not divisible by block size {blk_elems} for '{resolved}'"
            )));
        }
        let row_bytes = (cols / blk_elems) * blk_bytes;
        let shard = &self.shards[meta.shard_idx];
        let base = shard
            .data_start
            .checked_add(usize::try_from(meta.rel_offset).map_err(|_| {
                InferError::InvalidArtifact(format!("GGUF offset overflow for '{resolved}'"))
            })?)
            .and_then(|b| b.checked_add(row_idx.checked_mul(row_bytes)?))
            .ok_or_else(|| InferError::InvalidArtifact(format!("GGUF row offset overflow for '{resolved}'")))?;
        let end = base
            .checked_add(row_bytes)
            .ok_or_else(|| InferError::InvalidArtifact(format!("GGUF row end overflow for '{resolved}'")))?;
        let slice = shard.mmap.as_slice();
        if end > slice.len() {
            return Err(InferError::InvalidArtifact(format!(
                "GGUF row range {base}..{end} exceeds file len {}",
                slice.len()
            )));
        }
        dequant::dequantize_blocks(meta.ggml_type, &slice[base..end], out)
    }

    fn resolve_3d_expert_layout(&self, name: &str, expert_idx: usize) -> Option<Resolved3dExpert> {
        let resolved = self.resolve_name(name)?;
        let meta = self.tensors.get(resolved)?;
        if meta.dims.len() != 3 {
            return None;
        }
        let quant_kind = meta.ggml_type.to_hal_quant_kind()?;
        let (blk_elems, blk_bytes) = meta.ggml_type.block_layout()?;
        let in_dim = meta.dims[0];
        let out_dim = meta.dims[1];
        let num_experts = meta.dims[2];
        if expert_idx >= num_experts
            || in_dim == 0
            || out_dim == 0
            || !in_dim.is_multiple_of(blk_elems)
        {
            return None;
        }
        let row_bytes = (in_dim / blk_elems).checked_mul(blk_bytes)?;
        let byte_len = out_dim.checked_mul(row_bytes)?;
        let expert_off = u64::try_from(expert_idx)
            .ok()?
            .checked_mul(u64::try_from(byte_len).ok()?)?;
        let shard = self.shards.get(meta.shard_idx)?;
        let file_offset = u64::try_from(shard.data_start)
            .ok()?
            .checked_add(meta.rel_offset)?
            .checked_add(expert_off)?;
        let end = file_offset.checked_add(u64::try_from(byte_len).ok()?)?;
        if end > u64::try_from(shard.mmap.len()).ok()? {
            return None;
        }
        Some(Resolved3dExpert {
            shard_idx: meta.shard_idx,
            file_offset,
            byte_len,
            quant_kind,
            out_dim,
            in_dim,
        })
    }

    /// Returns a zero-copy `GgmlRawView` for one expert slice (`expert_idx`) of a 3D quantized/half
    /// GGML tensor `[in_dim, out_dim, num_experts]` without dequantizing to F32.
    #[must_use]
    pub fn raw_3d_expert_view(&self, name: &str, expert_idx: usize) -> Option<GgmlRawView> {
        let info = self.resolve_3d_expert_layout(name, expert_idx)?;
        let shard = self.shards.get(info.shard_idx)?;
        let byte_offset = usize::try_from(info.file_offset).ok()?;
        Some(GgmlRawView {
            kind: info.quant_kind,
            out_dim: info.out_dim,
            in_dim: info.in_dim,
            mmap: Arc::clone(&shard.mmap),
            byte_offset,
            byte_len: info.byte_len,
        })
    }

    /// Returns the on-disk shard path and byte offset for one expert slice (`expert_idx`) of a 3D
    /// MoE GGML tensor `[in_dim, out_dim, num_experts]` (e.g. for async NVMe Direct-IO loading).
    #[must_use]
    pub fn shard_file_span_3d_expert(
        &self,
        name: &str,
        expert_idx: usize,
    ) -> Option<GgufExpertShardSpan> {
        let info = self.resolve_3d_expert_layout(name, expert_idx)?;
        let shard_path = self.shard_paths.get(info.shard_idx)?.clone();
        Some(GgufExpertShardSpan {
            shard_path,
            file_offset: info.file_offset,
            byte_len: info.byte_len,
            quant_kind: info.quant_kind,
            out_dim: info.out_dim,
            in_dim: info.in_dim,
        })
    }
}

pub(crate) fn dequantize_raw_blocks(
    ggml_type: GgmlType,
    raw: &[u8],
    out: &mut [f32],
) -> Result<(), InferError> {
    dequant::dequantize_blocks(ggml_type, raw, out)
}

/// Returns `true` if `path` points to a `.gguf` file or a directory containing `.gguf`
/// checkpoints without `.safetensors` shards.
pub(crate) fn is_gguf_checkpoint_path(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return true;
    }
    if !path.is_dir() {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    let mut has_gguf = false;
    let mut has_safetensors = false;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        if p.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.starts_with('.'))
        {
            continue;
        }
        let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if ext.eq_ignore_ascii_case("gguf") {
            has_gguf = true;
        } else if ext.eq_ignore_ascii_case("safetensors") {
            has_safetensors = true;
        }
    }
    has_gguf && !has_safetensors
}

/// Returns `true` if `name` is a multimodal projector GGUF filename (`mmproj*.gguf`,
/// `*-mmproj.gguf`, or `*_mmproj.gguf`, case-insensitive).
pub(crate) fn is_mmproj_gguf_filename(name: &str) -> bool {
    if name.starts_with('.') {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".gguf")
        && (lower.starts_with("mmproj") || lower.contains("-mmproj") || lower.contains("_mmproj"))
}

/// Returns `true` if `name` is an auxiliary GGUF sidecar (multimodal projector, MTP head,
/// EAGLE/DFlash draft head) that must be excluded from primary model shards.
pub(crate) fn is_gguf_sidecar_filename(name: &str) -> bool {
    let fname = name.to_ascii_lowercase();
    fname.starts_with("mmproj")
        || fname.contains("-mmproj")
        || fname.contains("_mmproj")
        || fname.starts_with("mtp-")
        || fname.starts_with("mtp_")
        || fname.contains("-mtp-")
        || fname.contains("_mtp_")
        || fname.ends_with("-mtp.gguf")
        || fname.ends_with("_mtp.gguf")
        || fname.starts_with("eagle")
        || fname.contains("-eagle")
        || fname.contains("_eagle")
        || fname.starts_with("draft-")
        || fname.starts_with("draft_")
        || fname.starts_with("dflash")
        || fname.contains("-dflash")
        || fname.contains("_dflash")
}

/// Discovers primary `.gguf` shards in `dir` (filtering out auxiliary `mmproj` / `mtp` / `eagle`
/// / `draft` / `dflash` sidecars) and rejects ambiguous directories containing multiple unrelated
/// `.gguf` models.
pub(crate) fn collect_primary_gguf_shards(dir: &Path) -> Result<Vec<PathBuf>, InferError> {
    let mut shards = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if fname.starts_with('.') || is_gguf_sidecar_filename(fname) {
            continue;
        }
        shards.push(path);
    }
    shards.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    if shards.is_empty() {
        return Err(InferError::InvalidArtifact(format!(
            "no primary .gguf model files found in {}",
            dir.display()
        )));
    }
    if shards.len() == 1 {
        return Ok(shards);
    }
    // Validate that multi-file GGUF directory forms a single contiguous `*-00001-of-NNNNN.gguf` split set.
    let mut expected_prefix: Option<(String, usize)> = None;
    let mut seen_parts = Vec::with_capacity(shards.len());
    for path in &shards {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let Some((prefix, part_idx, total_parts)) = parse_gguf_split_stem(stem) else {
            return Err(InferError::InvalidArtifact(format!(
                "multiple unrelated .gguf files in {}; pass the exact .gguf file path instead of directory",
                dir.display()
            )));
        };
        match &expected_prefix {
            None => expected_prefix = Some((prefix.to_ascii_lowercase(), total_parts)),
            Some((exp_pref, exp_total)) => {
                if !prefix.eq_ignore_ascii_case(exp_pref) || total_parts != *exp_total {
                    return Err(InferError::InvalidArtifact(format!(
                        "multiple distinct split .gguf models in {}; pass the exact shard or separate directories",
                        dir.display()
                    )));
                }
            }
        }
        seen_parts.push(part_idx);
    }
    if let Some((_, total_parts)) = expected_prefix {
        seen_parts.sort_unstable();
        if seen_parts.len() != total_parts
            || seen_parts.iter().enumerate().any(|(i, &p)| p != i + 1)
        {
            return Err(InferError::InvalidArtifact(format!(
                "incomplete split .gguf shard set in {}: expected parts 1..={total_parts}, found {seen_parts:?}",
                dir.display()
            )));
        }
    }
    Ok(shards)
}

fn parse_gguf_split_stem(stem: &str) -> Option<(&str, usize, usize)> {
    // Matches `<prefix>-00001-of-00003`
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, part_str) = before_of.rsplit_once('-')?;
    if prefix.is_empty() || part_str.len() != 5 || !part_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let part = part_str.parse::<usize>().ok()?;
    let total = total_str.parse::<usize>().ok()?;
    if part == 0 || total < 2 || part > total {
        return None;
    }
    Some((prefix, part, total))
}

/// Discovers optional multimodal projector (`mmproj*.gguf`, `*-mmproj.gguf`, or `*_mmproj.gguf`) files in `dir`.
pub(crate) fn collect_mmproj_gguf_files(dir: &Path) -> Result<Vec<PathBuf>, InferError> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if is_mmproj_gguf_filename(fname) {
            files.push(path);
        }
    }
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    Ok(files)
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn gguf_v3_parses_metadata_and_dequantizes_q4_0_and_q8_0() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("tiny.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        buf.extend_from_slice(&4u64.to_le_bytes()); // 4 KV entries

        // KV 1: general.architecture = "qwen3"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen3");
        // KV 2: qwen3.block_count = 2
        push_str(&mut buf, "qwen3.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        // KV 3: qwen3.embedding_length = 64
        push_str(&mut buf, "qwen3.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&64u32.to_le_bytes());
        // KV 4: qwen3.attention.head_count = 4
        push_str(&mut buf, "qwen3.attention.head_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());

        // Tensor 0: w_q4 [32] Q4_0 at offset 0 (18 bytes -> next aligned to 32)
        push_str(&mut buf, "w_q4");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // Q4_0
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: w_q8 [32] Q8_0 at offset 32 (34 bytes)
        push_str(&mut buf, "w_q8");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
        buf.extend_from_slice(&32u64.to_le_bytes());

        // Pad to 32-byte alignment
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        // Payload 0: Q4_0 scale = 0.5, low nibbles = 10 (+2 -> 1.0), high nibbles = 6 (-2 -> -1.0)
        buf.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        buf.extend(std::iter::repeat_n((6u8 << 4) | 10u8, 16));
        buf.resize(buf.len() + 14, 0); // pad to offset 32

        // Payload 1: Q8_0 scale = 0.25, values = +4 (-> 1.0)
        buf.extend_from_slice(&f16::from_f32(0.25).to_le_bytes());
        buf.extend(std::iter::repeat_n(4u8, 32));
        std::fs::write(&path, &buf)?;

        let store = GgufStore::open(&path)?;
        let summary = store.arch_summary().ok_or("missing arch summary")?;
        assert_eq!(summary.architecture, "qwen3");
        assert_eq!(summary.num_layers, 2);
        assert_eq!(summary.hidden_size, 64);
        assert_eq!(summary.num_heads, 4);

        let arch_cfg = crate::placement::config::ModelArchConfig::from_gguf(&store)?;
        assert_eq!(arch_cfg.family, crate::placement::config::ModelFamily::Qwen3);
        assert_eq!(arch_cfg.head_dim, 16);
        assert_eq!(arch_cfg.num_hidden_layers, 2);

        let (dims4, q4) = store.read_f32("w_q4")?;
        assert_eq!(dims4, vec![32]);
        assert!((q4[0] - 1.0).abs() < 1e-3);
        assert!((q4[16] + 1.0).abs() < 1e-3);

        let (dims8, q8) = store.read_f32("w_q8")?;
        assert_eq!(dims8, vec![32]);
        assert!(q8.iter().all(|&v| (v - 1.0).abs() < 1e-3));
        Ok(())
    }

    #[test]
    fn gguf_k_quants_and_unified_safetensors_store_bridge_work()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::loader::safetensors::SafeTensorsStore;

        // Verify all 5 K-quant block layouts + non-NaN dequantization
        for (ty, expected_bytes) in [
            (GgmlType::Q2K, 84usize),
            (GgmlType::Q3K, 110),
            (GgmlType::Q4K, 144),
            (GgmlType::Q5K, 176),
            (GgmlType::Q6K, 210),
        ] {
            assert_eq!(ty.block_layout(), Some((256, expected_bytes)));
            let mut raw = vec![0u8; expected_bytes];
            let one_f16 = f16::from_f32(1.0).to_le_bytes();
            match ty {
                GgmlType::Q2K => raw[80..82].copy_from_slice(&one_f16),
                GgmlType::Q3K => raw[108..110].copy_from_slice(&one_f16),
                GgmlType::Q4K | GgmlType::Q5K => {
                    raw[0..2].copy_from_slice(&one_f16);
                    raw[4] = 1; // sc0 = 1
                    raw[5] = 1; // sc1 = 1
                    raw[16] = 0x21; // lo=1, hi=2
                }
                GgmlType::Q6K => {
                    raw[208..210].copy_from_slice(&one_f16);
                    raw[192] = 1; // sc = 1
                }
                _ => {}
            }
            let mut out = vec![0.0f32; 256];
            dequant::dequantize_blocks(ty, &raw, &mut out)?;
            assert!(out.iter().all(|v| v.is_finite()), "{ty:?} produced non-finite values");
            if ty == GgmlType::Q4K {
                assert!((out[0] - 1.0).abs() < 1e-4, "Q4_K[0]={}", out[0]);
                assert!((out[32] - 2.0).abs() < 1e-4, "Q4_K[32]={}", out[32]);
            }
        }

        // Verify SafeTensorsStore transparently opens a GGUF file and maps HF names + reversed dims
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("model.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes()); // GGUF [cols=4, rows=2] -> HF [2, 4]
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for i in 0..8 {
            buf.extend_from_slice(&(i as f32).to_le_bytes());
        }
        std::fs::write(&path, &buf)?;

        let store = SafeTensorsStore::open_dir(tmp.path())?;
        assert!(store.contains("model.embed_tokens.weight"));
        let (shape, vals) = store.read_f32("model.embed_tokens.weight")?;
        assert_eq!(shape, vec![2, 4]);
        assert_eq!(vals.len(), 8);
        let rr = store.open_row_reader("model.embed_tokens.weight")?;
        assert_eq!((rr.rows(), rr.cols()), (2, 4));
        let mut row1 = [0.0f32; 4];
        rr.read_row_into(1, &mut row1)?;
        assert_eq!(row1, [4.0, 5.0, 6.0, 7.0]);
        Ok(())
    }

    #[test]
    fn gguf_2026_quant_types_map_to_hal_and_dequantize_mxfp4_iq4()
    -> Result<(), Box<dyn std::error::Error>> {
        let cases = [
            (6_u32, GgmlType::Q5_0, GgmlQuantKind::Q50, (32, 22)),
            (7, GgmlType::Q5_1, GgmlQuantKind::Q51, (32, 24)),
            (11, GgmlType::Q3K, GgmlQuantKind::Q3K, (256, 110)),
            (13, GgmlType::Q5K, GgmlQuantKind::Q5K, (256, 176)),
            (20, GgmlType::Iq4Nl, GgmlQuantKind::Iq4Nl, (32, 18)),
            (23, GgmlType::Iq4Xs, GgmlQuantKind::Iq4Xs, (256, 136)),
            (39, GgmlType::Mxfp4, GgmlQuantKind::Mxfp4, (32, 17)),
        ];
        for (id, ty, kind, layout) in cases {
            assert_eq!(GgmlType::from_u32(id), ty);
            assert_eq!(ty.to_hal_quant_kind(), Some(kind));
            assert_eq!(ty.block_layout(), Some(layout));
        }

        // Build a minimal GGUF containing a 2D MXFP4 [32, 2] matrix (HF [2, 32])
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("mxfp4.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut buf, "blk.0.ffn_gate_exps.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&39u32.to_le_bytes()); // MXFP4
        buf.extend_from_slice(&0u64.to_le_bytes());
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        // 2 rows * 17 bytes; e8m0=127 (scale_half=0.5), byte=0x11 -> KVALUES_MXFP4[1]=1 -> 0.5
        for _ in 0..2 {
            buf.push(127);
            buf.extend_from_slice(&[0x11_u8; 16]);
        }
        std::fs::write(&path, &buf)?;

        let store = GgufStore::open(&path)?;
        let view = store
            .raw_2d_view("model.layers.0.mlp.experts.gate_proj")
            .ok_or("missing MXFP4 raw_2d_view")?;
        assert_eq!(view.kind, GgmlQuantKind::Mxfp4);
        assert_eq!((view.out_dim, view.in_dim), (2, 32));
        let (_, deq) = store.read_f32("blk.0.ffn_gate_exps.weight")?;
        assert_eq!(deq.len(), 64);
        assert!(deq.iter().all(|&v| (v - 0.5).abs() < 1e-6));
        Ok(())
    }

    #[test]
    fn raw_3d_expert_view_slices_mxfp4_experts_zero_copy()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("moe3d.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut buf, "blk.0.ffn_gate_exps.weight");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes()); // in_dim
        buf.extend_from_slice(&2u64.to_le_bytes()); // out_dim
        buf.extend_from_slice(&2u64.to_le_bytes()); // num_experts
        buf.extend_from_slice(&39u32.to_le_bytes()); // MXFP4
        buf.extend_from_slice(&0u64.to_le_bytes());
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        // Expert 0: 2 rows * 17 bytes = 34 bytes (e8m0=127 -> 0.5)
        for _ in 0..2 {
            buf.push(127);
            buf.extend_from_slice(&[0x11_u8; 16]);
        }
        // Expert 1: 2 rows * 17 bytes = 34 bytes (distinct bytes)
        for _ in 0..2 {
            buf.push(129);
            buf.extend_from_slice(&[0x22_u8; 16]);
        }
        std::fs::write(&path, &buf)?;

        let store = GgufStore::open(&path)?;
        let v0 = store
            .raw_3d_expert_view("model.layers.0.mlp.experts.gate_proj", 0)
            .ok_or("missing expert 0 raw_3d_expert_view")?;
        assert_eq!((v0.out_dim, v0.in_dim, v0.byte_len), (2, 32, 34));
        assert_eq!(v0.as_bytes()[0], 127);
        let v1 = store
            .raw_3d_expert_view("model.layers.0.mlp.experts.gate_proj", 1)
            .ok_or("missing expert 1 raw_3d_expert_view")?;
        assert_eq!(v1.as_bytes()[0], 129);
        assert!(store.raw_3d_expert_view("model.layers.0.mlp.experts.gate_proj", 2).is_none());

        assert_eq!(store.shard_paths(), std::slice::from_ref(&path));
        let s0 = store
            .shard_file_span_3d_expert("model.layers.0.mlp.experts.gate_proj", 0)
            .ok_or("missing expert 0 shard_file_span_3d_expert")?;
        assert_eq!(s0.shard_path, path);
        assert_eq!(s0.file_offset, v0.byte_offset as u64);
        assert_eq!(s0.byte_len, 34);
        assert_eq!(s0.quant_kind, GgmlQuantKind::Mxfp4);
        assert_eq!((s0.out_dim, s0.in_dim), (2, 32));
        let s1 = store
            .shard_file_span_3d_expert("model.layers.0.mlp.experts.gate_proj", 1)
            .ok_or("missing expert 1 shard_file_span_3d_expert")?;
        assert_eq!(s1.file_offset, s0.file_offset + 34);
        assert!(store.shard_file_span_3d_expert("model.layers.0.mlp.experts.gate_proj", 2).is_none());

        // Multi-shard check: expert tensor placed in shard 1 reports shard 1's path and exact file offset
        let shard0_path = tmp.path().join("split-00001-of-00002.gguf");
        let shard1_path = tmp.path().join("split-00002-of-00002.gguf");
        write_minimal_gguf(&shard0_path, "token_embd.weight", 1.0)?;
        std::fs::copy(&path, &shard1_path)?;
        let multi = GgufStore::open_shards(&[shard0_path.clone(), shard1_path.clone()])?;
        assert_eq!(multi.shard_paths(), &[shard0_path, shard1_path.clone()]);
        let ms1 = multi
            .shard_file_span_3d_expert("model.layers.0.mlp.experts.gate_proj", 1)
            .ok_or("missing multi-shard expert 1 span")?;
        assert_eq!(ms1.shard_path, shard1_path);
        assert_eq!(ms1.file_offset, s1.file_offset);
        assert_eq!(ms1.byte_len, 34);
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(&ms1.shard_path)?;
        f.seek(SeekFrom::Start(ms1.file_offset))?;
        let mut disk_bytes = vec![0u8; ms1.byte_len];
        f.read_exact(&mut disk_bytes)?;
        assert_eq!(disk_bytes, v1.as_bytes());
        Ok(())
    }

    #[test]
    fn all_25_gguf_types_map_to_hal_and_dequantize() -> Result<(), Box<dyn std::error::Error>> {
        let cases = [
            (0_u32, GgmlType::F32, GgmlQuantKind::F32, (1_usize, 4_usize)),
            (1, GgmlType::F16, GgmlQuantKind::F16, (1, 2)),
            (2, GgmlType::Q4_0, GgmlQuantKind::Q40, (32, 18)),
            (3, GgmlType::Q4_1, GgmlQuantKind::Q41, (32, 20)),
            (6, GgmlType::Q5_0, GgmlQuantKind::Q50, (32, 22)),
            (7, GgmlType::Q5_1, GgmlQuantKind::Q51, (32, 24)),
            (8, GgmlType::Q8_0, GgmlQuantKind::Q80, (32, 34)),
            (10, GgmlType::Q2K, GgmlQuantKind::Q2K, (256, 84)),
            (11, GgmlType::Q3K, GgmlQuantKind::Q3K, (256, 110)),
            (12, GgmlType::Q4K, GgmlQuantKind::Q4K, (256, 144)),
            (13, GgmlType::Q5K, GgmlQuantKind::Q5K, (256, 176)),
            (14, GgmlType::Q6K, GgmlQuantKind::Q6K, (256, 210)),
            (16, GgmlType::Iq2Xxs, GgmlQuantKind::Iq2Xxs, (256, 66)),
            (17, GgmlType::Iq2Xs, GgmlQuantKind::Iq2Xs, (256, 74)),
            (18, GgmlType::Iq3Xxs, GgmlQuantKind::Iq3Xxs, (256, 98)),
            (19, GgmlType::Iq1S, GgmlQuantKind::Iq1S, (256, 50)),
            (20, GgmlType::Iq4Nl, GgmlQuantKind::Iq4Nl, (32, 18)),
            (21, GgmlType::Iq3S, GgmlQuantKind::Iq3S, (256, 110)),
            (22, GgmlType::Iq2S, GgmlQuantKind::Iq2S, (256, 82)),
            (23, GgmlType::Iq4Xs, GgmlQuantKind::Iq4Xs, (256, 136)),
            (29, GgmlType::Iq1M, GgmlQuantKind::Iq1M, (256, 56)),
            (30, GgmlType::Bf16, GgmlQuantKind::Bf16, (1, 2)),
            (34, GgmlType::Tq10, GgmlQuantKind::Tq10, (256, 54)),
            (35, GgmlType::Tq20, GgmlQuantKind::Tq20, (256, 66)),
            (39, GgmlType::Mxfp4, GgmlQuantKind::Mxfp4, (32, 17)),
        ];
        for (id, ty, kind, (elems, bytes)) in cases {
            assert_eq!(GgmlType::from_u32(id), ty);
            assert_eq!(ty.to_hal_quant_kind(), Some(kind));
            assert_eq!(ty.block_layout(), Some((elems, bytes)));
            let raw = vec![0u8; bytes];
            let mut out = vec![0.0_f32; elems];
            dequant::dequantize_blocks(ty, &raw, &mut out)?;
            assert!(out.iter().all(|v| v.is_finite()), "{ty:?} produced non-finite values");
        }
        Ok(())
    }

    fn write_minimal_gguf(path: &Path, tensor_name: &str, val: f32) -> Result<(), Box<dyn std::error::Error>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut buf, tensor_name);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&val.to_le_bytes());
        std::fs::write(path, &buf)?;
        Ok(())
    }

    #[test]
    fn suffix_mmproj_gemma4_and_ministral3_discovered_and_excluded_from_primary_shards()
        -> Result<(), Box<dyn std::error::Error>> {
            assert!(is_gguf_sidecar_filename("gemma-4-E2B-it-mmproj.gguf"));
            assert!(is_gguf_sidecar_filename("gemma-4-26B-it-mmproj.gguf"));
            assert!(is_gguf_sidecar_filename("Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf"));
            assert!(is_gguf_sidecar_filename("model_mmproj.gguf"));
            assert!(is_gguf_sidecar_filename("mmproj-Qwen3-VL-4B-F16.gguf"));
            assert!(is_gguf_sidecar_filename("mtp-Qwen4-35B-A3B-Q4_0.gguf"));
            assert!(is_gguf_sidecar_filename("eagle3-gpt-oss-120b-Q8_0.gguf"));
            assert!(is_gguf_sidecar_filename("Qwen3-8B-dflash.gguf"));
            assert!(!is_gguf_sidecar_filename("gemma-4-E2B_q4_0-it.gguf"));
            assert!(!is_gguf_sidecar_filename("Ministral-3-8B-Instruct-2512-Q4_K_M.gguf"));
    
            // 1. Google Gemma-4 official suffix `-mmproj.gguf`
            let tmp_gemma = tempfile::tempdir()?;
            let gemma_main = tmp_gemma.path().join("gemma-4-E2B_q4_0-it.gguf");
            let gemma_mmproj = tmp_gemma.path().join("gemma-4-E2B-it-mmproj.gguf");
            write_minimal_gguf(&gemma_main, "token_embd.weight", 1.5)?;
            write_minimal_gguf(&gemma_mmproj, "v.post_ln.weight", 2.5)?;
            std::fs::write(tmp_gemma.path().join("dflash-draft.gguf"), b"GGUF")?;
            // macOS SMB/exFAT AppleDouble metadata dotfiles must never break shard or mmproj discovery.
            std::fs::write(tmp_gemma.path().join("._gemma-4-E2B_q4_0-it.gguf"), b"appledouble")?;
            std::fs::write(tmp_gemma.path().join("._gemma-4-E2B-it-mmproj.gguf"), b"appledouble")?;
    
            let primary_gemma = collect_primary_gguf_shards(tmp_gemma.path())?;
            assert_eq!(primary_gemma, vec![gemma_main.clone()]);
            let mmproj_gemma = collect_mmproj_gguf_files(tmp_gemma.path())?;
            assert_eq!(mmproj_gemma, vec![gemma_mmproj.clone()]);
    
            let gemma_store = GgufStore::open_dir_or_file(tmp_gemma.path())?;
            assert!(gemma_store.tensors.contains_key("token_embd.weight"));
            assert!(gemma_store.tensors.contains_key("v.post_ln.weight"));
    
            // 2. Mistral official suffix `-mmproj.gguf`
            let tmp_mistral = tempfile::tempdir()?;
            let mistral_main = tmp_mistral
                .path()
                .join("Ministral-3-8B-Instruct-2512-Q4_K_M.gguf");
            let mistral_mmproj = tmp_mistral
                .path()
                .join("Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf");
            write_minimal_gguf(&mistral_main, "token_embd.weight", 3.5)?;
            write_minimal_gguf(&mistral_mmproj, "v.patch_embd.weight", 4.5)?;
    
            let primary_mistral = collect_primary_gguf_shards(tmp_mistral.path())?;
            assert_eq!(primary_mistral, vec![mistral_main]);
            let mmproj_mistral = collect_mmproj_gguf_files(tmp_mistral.path())?;
            assert_eq!(mmproj_mistral, vec![mistral_mmproj]);
    
            let mistral_store = GgufStore::open_dir_or_file(tmp_mistral.path())?;
            assert!(mistral_store.tensors.contains_key("token_embd.weight"));
            assert!(mistral_store.tensors.contains_key("v.patch_embd.weight"));
            Ok(())
        }
    
        #[test]
        fn read_f32_parallel_rows_matches_single_thread_bit_exact()
        -> Result<(), Box<dyn std::error::Error>> {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join("parallel_embd.gguf");
            let cols = 256usize;
            let rows = 300usize;
            let row_bytes = 144usize; // Q4_K: 256 elems = 144 bytes
            let mut raw_q4k = Vec::with_capacity(rows * row_bytes);
            for r in 0..rows {
                let d = half::f16::from_f32(0.01 * ((r % 17) as f32 + 1.0));
                let dmin = half::f16::from_f32(0.002 * ((r % 7) as f32));
                raw_q4k.extend_from_slice(&d.to_le_bytes());
                raw_q4k.extend_from_slice(&dmin.to_le_bytes());
                for j in 0..12u8 {
                    raw_q4k.push(((r as u8).wrapping_mul(3).wrapping_add(j)) & 0x3F);
                }
                for j in 0..128u8 {
                    raw_q4k.push((r as u8).wrapping_add(j.wrapping_mul(5)));
                }
            }
    
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            push_str(&mut buf, "token_embd.weight");
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&(cols as u64).to_le_bytes());
            buf.extend_from_slice(&(rows as u64).to_le_bytes());
            buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
            buf.extend_from_slice(&0u64.to_le_bytes());
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            buf.extend_from_slice(&raw_q4k);
            std::fs::write(&path, &buf)?;
    
            let store = GgufStore::open(&path)?;
            let (dims, par_f32) = store.read_f32("token_embd.weight")?;
            assert_eq!(dims, vec![cols, rows]);
            let mut seq_f32 = vec![0.0f32; cols * rows];
            dequant::dequantize_blocks(GgmlType::Q4K, &raw_q4k, &mut seq_f32)?;
            let par_bits: Vec<u32> = par_f32.iter().map(|v| v.to_bits()).collect();
            let seq_bits: Vec<u32> = seq_f32.iter().map(|v| v.to_bits()).collect();
            assert_eq!(par_bits, seq_bits);
            Ok(())
        }
}
