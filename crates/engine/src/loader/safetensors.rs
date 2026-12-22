//! Pure safe Rust unified L2 weight store over `.safetensors` (single/sharded with cached
//! `Arc<ReadOnlyMmap>` and FP8 `_scale_inv` block dequantization), `.prism` (`16KB`-aligned
//! zero-copy container), and `.gguf` (single/multi-shard zero-copy GGML block reader).

mod quant;

pub use quant::{
    NativeQuantKind, NativeQuantView, SafeTensorsRawSpan, e2m1_to_f32, fp8_e4m3_to_f32,
    ue8m0_to_f32,
};

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use prism_hal::{GgmlQuantKind, ReadOnlyMmap};
use serde::Deserialize;

use crate::error::InferError;
pub use crate::loader::gguf::GgufExpertShardSpan;
use crate::loader::gguf::{GgmlRawView, GgufStore, mapper};
use crate::loader::prism_pack::{PrismReader, PrismTensorEncoding};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeDtype {
    F64,
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E8M0,
    I64,
    I32,
    I16,
    I8,
    U32,
    U16,
    U8,
    Bool,
}

impl SafeDtype {
    fn parse(raw: &str) -> Result<Self, InferError> {
        match raw {
            "F64" => Ok(Self::F64),
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E8M0" | "UE8M0" | "E8M0" => Ok(Self::F8E8M0),
            "I64" => Ok(Self::I64),
            "I32" => Ok(Self::I32),
            "I16" => Ok(Self::I16),
            "I8" => Ok(Self::I8),
            "U32" => Ok(Self::U32),
            "U16" => Ok(Self::U16),
            "U8" => Ok(Self::U8),
            "BOOL" => Ok(Self::Bool),
            other => Err(InferError::InvalidArtifact(format!(
                "unsupported safetensors dtype '{other}'"
            ))),
        }
    }

    pub const fn element_size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::F8E4M3 | Self::F8E8M0 | Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
    pub file_path: PathBuf,
    pub shard_idx: usize,
    pub data_start: u64,
    pub data_len: usize,
}

#[derive(Debug, Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Deserialize)]
struct ShardedIndex {
    weight_map: BTreeMap<String, String>,
}

/// Safe zero-copy `ReadOnlyMmap`-backed reader over `.safetensors`, `.prism`, or `.gguf` models.
pub struct SafeTensorsStore {
    tensors: BTreeMap<String, TensorMeta>,
    shards: Vec<Arc<ReadOnlyMmap>>,
    gguf: Option<Arc<GgufStore>>,
    prism: Option<Arc<PrismReader>>,
}

impl SafeTensorsStore {
    #[must_use]
    pub fn is_gguf(&self) -> bool {
        self.gguf.is_some()
    }

    pub fn open_dir(model_dir: &Path) -> Result<Self, InferError> {
        if model_dir.is_file() {
            return Self::open_file(model_dir);
        }
        let prism_single = model_dir.join("model.prism");
        if prism_single.is_file() {
            return Self::from_prism(PrismReader::open(&prism_single)?, &prism_single);
        }

        let index_path = model_dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path)?;
            let idx: ShardedIndex = serde_json::from_str(&text)?;
            if idx.weight_map.is_empty() {
                return Err(InferError::InvalidArtifact(format!(
                    "empty weight_map in {}",
                    index_path.display()
                )));
            }
            let mut uniq: Vec<String> = idx.weight_map.into_values().collect();
            uniq.sort();
            uniq.dedup();
            uniq.into_iter().map(|f| model_dir.join(f)).collect()
        } else {
            let single = model_dir.join("model.safetensors");
            if single.is_file() {
                vec![single]
            } else {
                let mut st_shards: Vec<PathBuf> = Vec::new();
                let mut prism_files: Vec<PathBuf> = Vec::new();
                for entry in std::fs::read_dir(model_dir)? {
                    let entry = entry?;
                    let path = entry.path();
                    if !path.is_file()
                        || path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .is_some_and(|n| n.starts_with('.'))
                    {
                        continue;
                    }
                    match path.extension().and_then(|ext| ext.to_str()) {
                        Some("safetensors") => st_shards.push(path),
                        Some("prism") => prism_files.push(path),
                        _ => {}
                    }
                }
                st_shards.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
                if st_shards.is_empty() {
                    if prism_files.len() == 1 {
                        let p = &prism_files[0];
                        return Self::from_prism(PrismReader::open(p)?, p);
                    }
                    if prism_files.len() > 1 {
                        return Err(InferError::InvalidArtifact(format!(
                            "multiple .prism files in {}; pass exact .prism file path",
                            model_dir.display()
                        )));
                    }
                    match GgufStore::open_dir_or_file(model_dir) {
                        Ok(gguf) => return Self::from_gguf(gguf),
                        Err(InferError::InvalidArtifact(msg))
                            if !msg.starts_with("no primary .gguf") =>
                        {
                            return Err(InferError::InvalidArtifact(msg));
                        }
                        Err(_) => {}
                    }
                    return Err(InferError::InvalidArtifact(format!(
                        "no .safetensors, model.safetensors.index.json, .prism, or .gguf in {}",
                        model_dir.display()
                    )));
                }
                st_shards
            }
        };

        Self::open_safetensors_shards(&files)
    }

    pub fn open_file(path: &Path) -> Result<Self, InferError> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        if ext.eq_ignore_ascii_case("prism") {
            return Self::from_prism(PrismReader::open(path)?, path);
        }
        if ext.eq_ignore_ascii_case("gguf") {
            return Self::from_gguf(GgufStore::open(path)?);
        }
        Self::open_safetensors_shards(&[path.to_path_buf()])
    }

    fn open_safetensors_shards(files: &[PathBuf]) -> Result<Self, InferError> {
        let mut tensors = BTreeMap::new();
        let mut shards = Vec::with_capacity(files.len());
        for (shard_idx, path) in files.iter().enumerate() {
            let mmap = Arc::new(ReadOnlyMmap::open(path)?);
            parse_safetensors_header(path, shard_idx, mmap.as_slice(), &mut tensors)?;
            shards.push(mmap);
        }
        Ok(Self {
            tensors,
            shards,
            gguf: None,
            prism: None,
        })
    }

    pub fn from_prism(reader: PrismReader, path: &Path) -> Result<Self, InferError> {
        let mut tensors = BTreeMap::new();
        for name in reader.tensor_names() {
            let Some(entry) = reader.entry(&name) else {
                continue;
            };
            let dtype = match entry.encoding {
                PrismTensorEncoding::F32
                | PrismTensorEncoding::W8Hadamard
                | PrismTensorEncoding::W4Hadamard => SafeDtype::F32,
                PrismTensorEncoding::F16 => SafeDtype::F16,
                PrismTensorEncoding::Bf16 => SafeDtype::BF16,
                PrismTensorEncoding::I64 => SafeDtype::I64,
            };
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name,
                    dtype,
                    shape: entry.shape.clone(),
                    file_path: path.to_path_buf(),
                    shard_idx: 0,
                    data_start: entry.data_offset,
                    data_len: usize::try_from(entry.data_len).unwrap_or(0),
                },
            );
        }
        Ok(Self {
            tensors,
            shards: Vec::new(),
            gguf: None,
            prism: Some(Arc::new(reader)),
        })
    }

    /// Opens one or more explicit GGUF files (e.g. sidecar `mtp-*.gguf`) into a `SafeTensorsStore`.
    pub fn open_gguf_files(paths: &[PathBuf]) -> Result<Self, InferError> {
        if paths.is_empty() {
            return Err(InferError::InvalidArtifact(
                "open_gguf_files requires at least one GGUF file path".to_owned(),
            ));
        }
        let gguf = GgufStore::open_shards(paths)?;
        Self::from_gguf(gguf)
    }

    fn from_gguf(gguf: GgufStore) -> Result<Self, InferError> {
        let mut tensors = BTreeMap::new();
        for (raw_name, meta) in &gguf.tensors {
            let shape = meta.hf_shape();
            let entry = TensorMeta {
                name: raw_name.clone(),
                dtype: SafeDtype::F32,
                shape,
                file_path: PathBuf::new(),
                shard_idx: meta.shard_idx,
                data_start: meta.rel_offset,
                data_len: meta.num_elements().saturating_mul(4),
            };
            tensors.insert(raw_name.clone(), entry.clone());
            let canonical = mapper::gguf_to_hf_canonical(raw_name);
            if canonical != *raw_name {
                let mut canon_entry = entry;
                canon_entry.name = canonical.clone();
                tensors.entry(canonical).or_insert(canon_entry);
            }
        }
        Ok(Self {
            tensors,
            shards: Vec::new(),
            gguf: Some(Arc::new(gguf)),
            prism: None,
        })
    }

    #[must_use]
    pub fn prism_reader(&self) -> Option<&Arc<PrismReader>> {
        self.prism.as_ref()
    }

    #[must_use]
    pub fn gguf_store(&self) -> Option<&Arc<GgufStore>> {
        self.gguf.as_ref()
    }

    /// Returns a zero-copy 2D quantized/half GGML view when backed by a GGUF or `.prism v3` store.
    #[must_use]
    pub fn ggml_2d_view(&self, name: &str) -> Option<GgmlRawView> {
        if let Some(gguf) = &self.gguf {
            return gguf.raw_2d_view(name);
        }
        self.prism.as_ref()?.raw_2d_view(name)
    }

    /// Returns a zero-copy 3D expert quantized/half GGML view when backed by a GGUF store.
    #[must_use]
    pub fn ggml_3d_expert_view(&self, name: &str, expert_idx: usize) -> Option<GgmlRawView> {
        self.gguf.as_ref()?.raw_3d_expert_view(name, expert_idx)
    }

    /// Returns the on-disk shard path and byte range for one 3D GGUF expert slice (`expert_idx`).
    #[must_use]
    pub fn gguf_expert_shard_span(
        &self,
        name: &str,
        expert_idx: usize,
    ) -> Option<GgufExpertShardSpan> {
        self.gguf.as_ref()?.shard_file_span_3d_expert(name, expert_idx)
    }

    pub fn contains(&self, name: &str) -> bool {
        if let Some(prism) = &self.prism {
            return prism.entry(name).is_some();
        }
        if let Some(gguf) = &self.gguf {
            return gguf.resolve_name(name).is_some();
        }
        self.tensors.contains_key(name)
    }

    pub fn detect_weight_prefix(&self) -> &'static str {
        if self.contains("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if self.contains("model.embed_tokens.weight") {
            "model."
        } else {
            ""
        }
    }

    pub fn meta(&self, name: &str) -> Option<&TensorMeta> {
        if let Some(m) = self.tensors.get(name) {
            return Some(m);
        }
        if let Some(gguf) = &self.gguf
            && let Some(resolved) = gguf.resolve_name(name)
        {
            return self.tensors.get(resolved);
        }
        None
    }

    /// Returns the logical tensor shape without reading or dequantizing tensor data.
    pub fn tensor_shape(&self, name: &str) -> Result<Vec<usize>, InferError> {
        if let Some(prism) = &self.prism {
            let entry = prism
                .entry(name)
                .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
            return Ok(entry.shape.clone());
        }
        if let Some(gguf) = &self.gguf {
            let resolved = gguf
                .resolve_name(name)
                .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
            return Ok(gguf.tensors[resolved].hf_shape());
        }
        let meta = self
            .meta(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
        let mut shape = meta.shape.clone();
        if meta.dtype == SafeDtype::U8
            && self.find_companion_scale_key(name).is_some()
            && let Some(last) = shape.last_mut()
        {
            *last = last.saturating_mul(2);
        }
        Ok(shape)
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Returns deduplicated primary weight/index tensor names for `.prism` streaming packing
    /// (excluding companion FP8 `*_scale_inv` tensors and GGUF duplicate raw-vs-canonical aliases).
    pub fn primary_tensor_names(&self) -> Vec<String> {
        if let Some(prism) = &self.prism {
            return prism.tensor_names();
        }
        if let Some(gguf) = &self.gguf {
            let mut names: Vec<String> = gguf
                .tensors
                .keys()
                .map(|raw| mapper::gguf_to_hf_canonical(raw))
                .collect();
            names.sort();
            names.dedup();
            return names;
        }
        let mut companion_scales = BTreeSet::new();
        for (name, meta) in &self.tensors {
            if matches!(meta.dtype, SafeDtype::F8E4M3 | SafeDtype::U8)
                && let Some(scale_key) = self.find_companion_scale_key(name)
            {
                companion_scales.insert(scale_key.to_owned());
                for aux in self.find_companion_aux_keys(name) {
                    companion_scales.insert(aux);
                }
            }
        }
        self.tensors
            .iter()
            .filter_map(|(name, meta)| {
                if companion_scales.contains(name) {
                    return None;
                }
                if meta.dtype == SafeDtype::U8 && self.find_companion_scale_key(name).is_some() {
                    return Some(name.clone());
                }
                if matches!(
                    meta.dtype,
                    SafeDtype::Bool
                        | SafeDtype::U8
                        | SafeDtype::U16
                        | SafeDtype::U32
                        | SafeDtype::F8E8M0
                ) {
                    return None;
                }
                Some(name.clone())
            })
            .collect()
    }

    /// Returns zero-copy raw `F16` or `BF16` bytes for native Safetensors half tensors.
    #[must_use]
    pub fn raw_half_bytes(&self, name: &str) -> Option<(PrismTensorEncoding, &[u8])> {
        if self.gguf.is_some() || self.prism.is_some() {
            return None;
        }
        let meta = self.tensors.get(name)?;
        let enc = match meta.dtype {
            SafeDtype::F16 => PrismTensorEncoding::F16,
            SafeDtype::BF16 => PrismTensorEncoding::Bf16,
            _ => return None,
        };
        let raw = self.safetensors_slice(meta).ok()?;
        Some((enc, raw))
    }

    /// Advises the OS page cache (`MADV_DONTNEED`) that all mapped shard pages can be reclaimed.
    pub fn advise_dontneed_all(&self) {
        if let Some(gguf) = &self.gguf {
            gguf.advise_dontneed_all();
            return;
        }
        if let Some(prism) = &self.prism {
            prism.mmap().advise_dontneed_all();
            return;
        }
        for shard in &self.shards {
            shard.advise_dontneed_all();
        }
    }

    /// Advises the OS page cache (`MADV_DONTNEED`) that tensor `name` pages can be reclaimed.
    pub fn advise_dontneed_tensor(&self, name: &str) {
        if let Some(gguf) = &self.gguf {
            gguf.advise_dontneed_tensor(name);
            return;
        }
        if let Some(prism) = &self.prism {
            if let Some(entry) = prism.entry(name) {
                prism
                    .mmap()
                    .advise_dontneed(entry.data_offset as usize, entry.data_len as usize);
            }
            return;
        }
        if let Some(meta) = self.tensors.get(name)
            && let Some(mmap) = self.shards.get(meta.shard_idx)
        {
            mmap.advise_dontneed(meta.data_start as usize, meta.data_len);
        }
    }

    pub fn total_bytes(&self) -> u64 {
        if let Some(prism) = &self.prism {
            return prism.total_bytes();
        }
        if let Some(gguf) = &self.gguf {
            return gguf.total_bytes();
        }
        self.tensors.values().map(|m| m.data_len as u64).sum()
    }

    /// Reads a tensor by name and converts `F32`/`F16`/`BF16`/`F8_E4M3`/`F64` (or GGML quants) into `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), InferError> {
        if let Some(prism) = &self.prism {
            return prism.read_f32(name);
        }
        if let Some(gguf) = &self.gguf {
            let (mut dims, values) = gguf.read_f32(name)?;
            dims.reverse();
            return Ok((dims, values));
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
        let raw = self.safetensors_slice(meta)?;
        if meta.dtype == SafeDtype::U8
            && let Some(scale_data) = self.read_companion_scale_data(name)?
        {
            let mut logical_shape = meta.shape.clone();
            if let Some(last) = logical_shape.last_mut() {
                *last = last.saturating_mul(2);
            }
            let mut values = quant::decode_packed_e2m1_slice(raw, 0, raw.len().saturating_mul(2));
            let pref = if scale_data.raw_ue8m0.is_some() { 32 } else { 16 };
            quant::apply_block_scale_slice(
                &logical_shape,
                0,
                &mut values,
                &scale_data.shape,
                &scale_data.values,
                pref,
            );
            return Ok((logical_shape, values));
        }
        let mut values = quant::decode_float_bytes(meta.dtype, raw, name)?;
        if meta.dtype == SafeDtype::F8E4M3
            && let Some(scale_data) = self.read_companion_scale_data(name)?
        {
            quant::apply_block_scale_slice(
                &meta.shape,
                0,
                &mut values,
                &scale_data.shape,
                &scale_data.values,
                128,
            );
        }
        Ok((meta.shape.clone(), values))
    }

    /// Reads an `I64` (or `I32`) integer tensor by name (e.g., Qwen4 PLE `layer_multipliers`).
    pub fn read_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>), InferError> {
        if let Some(prism) = &self.prism {
            return prism.read_i64(name);
        }
        if let Some(gguf) = &self.gguf {
            let (mut dims, vals_f32) = gguf.read_f32(name)?;
            dims.reverse();
            let vals = vals_f32.into_iter().map(|v| v.round() as i64).collect();
            return Ok((dims, vals));
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
        let raw = self.safetensors_slice(meta)?;
        let values: Vec<i64> = match meta.dtype {
            SafeDtype::I64 => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| i64::from_le_bytes(b))
                .collect(),
            SafeDtype::I32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i64::from(i32::from_le_bytes(b)))
                .collect(),
            other => {
                return Err(InferError::InvalidArtifact(format!(
                    "tensor '{name}' expected I64/I32, got {other:?}"
                )));
            }
        };
        Ok((meta.shape.clone(), values))
    }

    /// Reads a contiguous element slice `[elem_offset .. elem_offset + elem_count]` from a float tensor.
    /// Used for streaming 3D fused MoE expert slices (`[E, out, in]`) without materializing the full tensor.
    pub fn read_f32_slice(
        &self,
        name: &str,
        elem_offset: usize,
        elem_count: usize,
    ) -> Result<Vec<f32>, InferError> {
        if let Some(prism) = &self.prism {
            return prism.read_f32_slice(name, elem_offset, elem_count);
        }
        if let Some(gguf) = &self.gguf {
            return gguf.read_f32_slice(name, elem_offset, elem_count);
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
        if meta.dtype == SafeDtype::U8
            && let Some(scale_data) = self.read_companion_scale_data(name)?
        {
            let logical_elems = meta.data_len.saturating_mul(2);
            let end_elem = elem_offset.checked_add(elem_count).ok_or_else(|| {
                InferError::InvalidArtifact(format!("slice end overflow on '{name}'"))
            })?;
            if end_elem > logical_elems {
                return Err(InferError::InvalidArtifact(format!(
                    "slice [{elem_offset}..+{elem_count}] out of bounds for '{name}'"
                )));
            }
            let full_raw = self.safetensors_slice(meta)?;
            let mut out = quant::decode_packed_e2m1_slice(full_raw, elem_offset, elem_count);
            let mut logical_shape = meta.shape.clone();
            if let Some(last) = logical_shape.last_mut() {
                *last = last.saturating_mul(2);
            }
            let pref = if scale_data.raw_ue8m0.is_some() { 32 } else { 16 };
            quant::apply_block_scale_slice(
                &logical_shape,
                elem_offset,
                &mut out,
                &scale_data.shape,
                &scale_data.values,
                pref,
            );
            return Ok(out);
        }
        let es = meta.dtype.element_size();
        let byte_off = elem_offset
            .checked_mul(es)
            .ok_or_else(|| InferError::InvalidArtifact(format!("slice offset overflow on '{name}'")))?;
        let byte_len = elem_count
            .checked_mul(es)
            .ok_or_else(|| InferError::InvalidArtifact(format!("slice len overflow on '{name}'")))?;
        let end = byte_off
            .checked_add(byte_len)
            .ok_or_else(|| InferError::InvalidArtifact(format!("slice end overflow on '{name}'")))?;
        if end > meta.data_len {
            return Err(InferError::InvalidArtifact(format!(
                "slice [{elem_offset}..+{elem_count}] out of bounds for '{name}'"
            )));
        }
        let full_raw = self.safetensors_slice(meta)?;
        let mut out = quant::decode_float_bytes(meta.dtype, &full_raw[byte_off..end], name)?;
        if meta.dtype == SafeDtype::F8E4M3
            && let Some(scale_data) = self.read_companion_scale_data(name)?
        {
            quant::apply_block_scale_slice(
                &meta.shape,
                elem_offset,
                &mut out,
                &scale_data.shape,
                &scale_data.values,
                128,
            );
        }
        Ok(out)
    }

    /// Opens an on-demand row reader for a huge 2D embedding table (Gemma-4 PLE / Qwen4 N-gram shards)
    /// without loading the multi-GB table into wired RAM.
    pub fn open_row_reader(&self, name: &str) -> Result<SafeTensorRowReader, InferError> {
        if let Some(prism) = &self.prism {
            let entry = prism
                .entry(name)
                .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
            if entry.shape.len() != 2 {
                return Err(InferError::InvalidArtifact(format!(
                    "expected 2D tensor for row reader '{name}', got {:?}",
                    entry.shape
                )));
            }
            return Ok(SafeTensorRowReader {
                name: name.to_owned(),
                rows: entry.shape[0],
                cols: entry.shape[1],
                backing: RowReaderBacking::Prism(Arc::clone(prism)),
            });
        }
        if let Some(gguf) = &self.gguf {
            let resolved = gguf
                .resolve_name(name)
                .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
            let meta = &gguf.tensors[resolved];
            let shape = meta.hf_shape();
            if shape.len() != 2 {
                return Err(InferError::InvalidArtifact(format!(
                    "expected 2D tensor for row reader '{name}', got {shape:?}"
                )));
            }
            return Ok(SafeTensorRowReader {
                name: resolved.to_owned(),
                rows: shape[0],
                cols: shape[1],
                backing: RowReaderBacking::Gguf(Arc::clone(gguf)),
            });
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| InferError::InvalidArtifact(format!("missing tensor '{name}'")))?;
        if meta.shape.len() != 2 {
            return Err(InferError::InvalidArtifact(format!(
                "expected 2D tensor for row reader '{name}', got {:?}",
                meta.shape
            )));
        }
        let mmap = Arc::clone(self.shards.get(meta.shard_idx).ok_or_else(|| {
            InferError::InvalidArtifact(format!("missing shard mmap for '{name}'"))
        })?);
        Ok(SafeTensorRowReader {
            name: meta.name.clone(),
            rows: meta.shape[0],
            cols: meta.shape[1],
            backing: RowReaderBacking::SafeTensors {
                dtype: meta.dtype,
                data_start: meta.data_start,
                mmap,
            },
        })
    }

    fn safetensors_slice(&self, meta: &TensorMeta) -> Result<&[u8], InferError> {
        let mmap = self.shards.get(meta.shard_idx).ok_or_else(|| {
            InferError::InvalidArtifact(format!("invalid shard index for '{}'", meta.name))
        })?;
        let start = usize::try_from(meta.data_start).map_err(|_| {
            InferError::InvalidArtifact(format!("data_start overflow for '{}'", meta.name))
        })?;
        let end = start.checked_add(meta.data_len).ok_or_else(|| {
            InferError::InvalidArtifact(format!("data_end overflow for '{}'", meta.name))
        })?;
        let bytes = mmap.as_slice();
        if end > bytes.len() {
            return Err(InferError::InvalidArtifact(format!(
                "tensor '{}' range {start}..{end} exceeds shard len {}",
                meta.name,
                bytes.len()
            )));
        }
        Ok(&bytes[start..end])
    }
}

enum RowReaderBacking {
    SafeTensors {
        dtype: SafeDtype,
        data_start: u64,
        mmap: Arc<ReadOnlyMmap>,
    },
    Prism(Arc<PrismReader>),
    Gguf(Arc<GgufStore>),
}

/// Zero-copy on-demand row reader backed by shared `Arc<ReadOnlyMmap>` OS page cache.
pub struct SafeTensorRowReader {
    name: String,
    rows: usize,
    cols: usize,
    backing: RowReaderBacking,
}

impl SafeTensorRowReader {
    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns a zero-copy raw byte slice and raw GGML type ID for GPU-resident side-table upload
    /// when backed by a contiguous GGUF or float/half SafeTensors tensor.
    #[must_use]
    pub fn raw_gpu_table_bytes(&self) -> Option<(&[u8], u32)> {
        match &self.backing {
            RowReaderBacking::Gguf(gguf) => gguf.raw_2d_bytes(&self.name),
            RowReaderBacking::SafeTensors {
                dtype,
                data_start,
                mmap,
            } => {
                let ggml_type = match dtype {
                    SafeDtype::F32 => GgmlQuantKind::F32.ggml_type_id(),
                    SafeDtype::F16 => GgmlQuantKind::F16.ggml_type_id(),
                    SafeDtype::BF16 => GgmlQuantKind::Bf16.ggml_type_id(),
                    _ => return None,
                };
                let row_bytes = self.cols.checked_mul(dtype.element_size())?;
                let byte_len = self.rows.checked_mul(row_bytes)?;
                if byte_len == 0 {
                    return None;
                }
                let start = usize::try_from(*data_start).ok()?;
                let end = start.checked_add(byte_len)?;
                let slice = mmap.as_slice();
                if end > slice.len() {
                    return None;
                }
                Some((&slice[start..end], ggml_type))
            }
            RowReaderBacking::Prism(_) => None,
        }
    }

    /// Reads row `row_idx` into `out` (`out.len() == cols`) with zero syscalls and zero heap allocation.
    pub fn read_row_into(&self, row_idx: usize, out: &mut [f32]) -> Result<(), InferError> {
        if row_idx >= self.rows || out.len() != self.cols {
            return Err(InferError::InvalidArtifact(format!(
                "row {row_idx} / out_len {} out of bounds for '{}' [{}x{}]",
                out.len(),
                self.name,
                self.rows,
                self.cols
            )));
        }
        match &self.backing {
            RowReaderBacking::Prism(prism) => prism.read_row_f32(&self.name, row_idx, out),
            RowReaderBacking::Gguf(gguf) => gguf.read_row_f32(&self.name, row_idx, out),
            RowReaderBacking::SafeTensors {
                dtype,
                data_start,
                mmap,
            } => {
                let es = dtype.element_size();
                let row_bytes = self.cols * es;
                let start = (*data_start as usize)
                    .checked_add(row_idx.saturating_mul(row_bytes))
                    .ok_or_else(|| {
                        InferError::InvalidArtifact(format!("offset overflow for '{}'", self.name))
                    })?;
                let end = start.checked_add(row_bytes).ok_or_else(|| {
                    InferError::InvalidArtifact(format!("end offset overflow for '{}'", self.name))
                })?;
                let slice = mmap.as_slice();
                if end > slice.len() {
                    return Err(InferError::InvalidArtifact(format!(
                        "row {row_idx} range {start}..{end} exceeds mapped file len {} for '{}'",
                        slice.len(),
                        self.name
                    )));
                }
                quant::decode_float_bytes_into(*dtype, &slice[start..end], &self.name, out)
            }
        }
    }
}

fn parse_safetensors_header(
    path: &Path,
    shard_idx: usize,
    file_bytes: &[u8],
    out: &mut BTreeMap<String, TensorMeta>,
) -> Result<(), InferError> {
    if file_bytes.len() < 8 {
        return Err(InferError::InvalidArtifact(format!(
            "truncated safetensors header in {}",
            path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    len_buf.copy_from_slice(&file_bytes[..8]);
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 128 * 1024 * 1024 {
        return Err(InferError::InvalidArtifact(format!(
            "invalid safetensors header length {header_len} in {}",
            path.display()
        )));
    }
    let header_end = 8usize
        .checked_add(header_len as usize)
        .filter(|&end| end <= file_bytes.len())
        .ok_or_else(|| {
            InferError::InvalidArtifact(format!(
                "safetensors header exceeds file length in {}",
                path.display()
            ))
        })?;
    let header_bytes = &file_bytes[8..header_end];
    let header_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(header_bytes)?;
    let base_offset = 8 + header_len;
    let file_len_u64 = file_bytes.len() as u64;

    for (name, val) in header_map {
        if name == "__metadata__" {
            continue;
        }
        let parsed: RawTensorHeader = serde_json::from_value(val)?;
        let dtype = SafeDtype::parse(&parsed.dtype)?;
        let [start, end] = parsed.data_offsets;
        if end < start {
            return Err(InferError::InvalidArtifact(format!(
                "invalid data_offsets [{start}, {end}] for tensor '{name}'"
            )));
        }
        let raw_byte_len = end - start;
        let num_elements = parsed
            .shape
            .iter()
            .try_fold(1u64, |acc, &dim| {
                u64::try_from(dim).ok().and_then(|d| acc.checked_mul(d))
            })
            .ok_or_else(|| {
                InferError::InvalidArtifact(format!(
                    "tensor '{name}' shape {:?} overflows element count",
                    parsed.shape
                ))
            })?;
        let expected_bytes = num_elements
            .checked_mul(dtype.element_size() as u64)
            .ok_or_else(|| {
                InferError::InvalidArtifact(format!("tensor '{name}' expected byte size overflow"))
            })?;
        if raw_byte_len != expected_bytes {
            return Err(InferError::InvalidArtifact(format!(
                "tensor '{name}' data_offsets length {raw_byte_len} does not match expected {expected_bytes} bytes for dtype {dtype:?} and shape {:?}",
                parsed.shape
            )));
        }
        let data_len = usize::try_from(raw_byte_len).map_err(|_| {
            InferError::InvalidArtifact(format!(
                "tensor '{name}' byte length {raw_byte_len} exceeds usize"
            ))
        })?;
        let data_start = base_offset.checked_add(start).ok_or_else(|| {
            InferError::InvalidArtifact(format!("data_offsets start overflow for tensor '{name}'"))
        })?;
        let data_end = base_offset.checked_add(end).ok_or_else(|| {
            InferError::InvalidArtifact(format!("data_offsets end overflow for tensor '{name}'"))
        })?;
        if data_end > file_len_u64 {
            return Err(InferError::InvalidArtifact(format!(
                "tensor '{name}' data_offsets end {data_end} exceeds file size {file_len_u64}"
            )));
        }
        out.insert(
            name.clone(),
            TensorMeta {
                name,
                dtype,
                shape: parsed.shape,
                file_path: path.to_path_buf(),
                shard_idx,
                data_start,
                data_len,
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;

    use super::*;

    fn write_minimal_safetensors(
        path: &Path,
        tensor_name: &str,
        values: &[f32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let data_bytes = std::mem::size_of_val(values);
        let header = format!(
            "{{\"{tensor_name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[0,{data_bytes}]}}}}",
            values.len()
        );
        let header_bytes = header.as_bytes();
        let mut file = File::create(path)?;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        file.write_all(header_bytes)?;
        for &v in values {
            file.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    #[test]
    fn open_dir_scans_sorted_shards_and_detects_weight_prefix()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        write_minimal_safetensors(
            &dir.path().join("shard-00002.safetensors"),
            "model.language_model.norm.weight",
            &[1.0, 2.0],
        )?;
        write_minimal_safetensors(
            &dir.path().join("shard-00001.safetensors"),
            "model.language_model.embed_tokens.weight",
            &[3.0, 4.0],
        )?;

        let store = SafeTensorsStore::open_dir(dir.path())?;
        assert_eq!(store.detect_weight_prefix(), "model.language_model.");
        let (_, vals) = store.read_f32("model.language_model.embed_tokens.weight")?;
        assert_eq!(vals, vec![3.0, 4.0]);

        let std_dir = tempfile::tempdir()?;
        write_minimal_safetensors(
            &std_dir.path().join("model.safetensors"),
            "model.embed_tokens.weight",
            &[5.0],
        )?;
        let std_store = SafeTensorsStore::open_dir(std_dir.path())?;
        assert_eq!(std_store.detect_weight_prefix(), "model.");
        Ok(())
    }

    #[test]
    fn fp8_e4m3_applies_2d_block_scale_inv_and_ignores_bool_u32_metadata()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("fp8_block.safetensors");
        // 2x4 F8_E4M3 matrix (all bytes = 0x38 -> exp=7, mant=0 -> 1.0)
        // with 2x2 block scale_inv [[2.0, 3.0], [4.0, 5.0]] + auxiliary U32 tensor
        let header = r#"{
            "proj.weight":{"dtype":"F8_E4M3","shape":[2,4],"data_offsets":[0,8]},
            "proj.weight_scale_inv":{"dtype":"F32","shape":[2,2],"data_offsets":[8,24]},
            "aux.mask":{"dtype":"BOOL","shape":[2],"data_offsets":[24,26]},
            "aux.step":{"dtype":"U32","shape":[1],"data_offsets":[26,30]}
        }"#;
        let mut f = File::create(&path)?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header.as_bytes())?;
        f.write_all(&[0x38u8; 8])?; // 8 * 1.0 in F8_E4M3
        for s in [2.0f32, 3.0, 4.0, 5.0] {
            f.write_all(&s.to_le_bytes())?;
        }
        f.write_all(&[1u8, 0u8])?;
        f.write_all(&42u32.to_le_bytes())?;
        drop(f);

        let store = SafeTensorsStore::open_file(&path)?;
        assert_eq!(store.primary_tensor_names(), vec!["proj.weight".to_owned()]);
        let (shape, vals) = store.read_f32("proj.weight")?;
        assert_eq!(shape, vec![2, 4]);
        assert_eq!(vals, vec![2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0]);
        let row1 = store.read_f32_slice("proj.weight", 4, 4)?;
        assert_eq!(row1, vec![4.0, 4.0, 5.0, 5.0]);
        Ok(())
    }

    #[test]
    fn open_dir_rejects_empty_weight_map_in_index() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"metadata":{},"weight_map":{}}"#,
        )?;
        let err = match SafeTensorsStore::open_dir(dir.path()) {
            Ok(_) => return Err("expected empty weight_map error".into()),
            Err(e) => e,
        };
        assert!(matches!(err, InferError::InvalidArtifact(_)));
        Ok(())
    }

    #[test]
    fn parse_header_rejects_mismatched_byte_length_and_offset_overflow()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;

        // Case 1: trailing byte in data_offsets vs F32 shape [2] (9 bytes != 8 bytes)
        let bad_len_path = dir.path().join("bad_len.safetensors");
        let bad_header = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,9]}}"#;
        let mut f = File::create(&bad_len_path)?;
        f.write_all(&(bad_header.len() as u64).to_le_bytes())?;
        f.write_all(bad_header.as_bytes())?;
        f.write_all(&[0u8; 9])?;
        let err = match SafeTensorsStore::open_file(&bad_len_path) {
            Ok(_) => return Err("expected byte length mismatch error".into()),
            Err(e) => e,
        };
        assert!(matches!(err, InferError::InvalidArtifact(_)));

        // Case 2: base_offset + start overflows u64 (shape [0] -> expected 0 bytes, start=u64::MAX)
        let overflow_path = dir.path().join("overflow.safetensors");
        let overflow_header = format!(
            r#"{{"w":{{"dtype":"U8","shape":[0],"data_offsets":[{},{}]}}}}"#,
            u64::MAX,
            u64::MAX
        );
        let mut f2 = File::create(&overflow_path)?;
        f2.write_all(&(overflow_header.len() as u64).to_le_bytes())?;
        f2.write_all(overflow_header.as_bytes())?;
        let err2 = match SafeTensorsStore::open_file(&overflow_path) {
            Ok(_) => return Err("expected offset overflow error".into()),
            Err(e) => e,
        };
        assert!(matches!(err2, InferError::InvalidArtifact(_)));
        Ok(())
    }

    #[test]
    fn tensor_shape_covers_safetensors_prism_and_gguf_without_full_dequant()
    -> Result<(), Box<dyn std::error::Error>> {
        use half::f16;

        use crate::loader::prism_pack::{PrismWriteTensor, write_prism_v2};

        let dir = tempfile::tempdir()?;

        // 1. Native Safetensors: F32, FP8 + scale_inv, and packed U8 NVFP4 + scale
        let st_path = dir.path().join("shapes.safetensors");
        let header = r#"{
            "w.f32":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},
            "w.fp8":{"dtype":"F8_E4M3","shape":[2,4],"data_offsets":[24,32]},
            "w.fp8_scale_inv":{"dtype":"F32","shape":[2,2],"data_offsets":[32,48]},
            "w.nvfp4":{"dtype":"U8","shape":[2,4],"data_offsets":[48,56]},
            "w.nvfp4_scale":{"dtype":"F32","shape":[2,1],"data_offsets":[56,64]}
        }"#;
        let mut st = File::create(&st_path)?;
        st.write_all(&(header.len() as u64).to_le_bytes())?;
        st.write_all(header.as_bytes())?;
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            st.write_all(&v.to_le_bytes())?;
        }
        st.write_all(&[0x38u8; 8])?;
        for s in [1.0f32, 2.0, 3.0, 4.0] {
            st.write_all(&s.to_le_bytes())?;
        }
        st.write_all(&[0x21u8; 8])?;
        for s in [0.5f32, 1.0] {
            st.write_all(&s.to_le_bytes())?;
        }
        drop(st);

        let st_store = SafeTensorsStore::open_file(&st_path)?;
        assert_eq!(st_store.tensor_shape("w.f32")?, vec![2, 3]);
        assert_eq!(st_store.tensor_shape("w.fp8")?, vec![2, 4]);
        assert_eq!(st_store.tensor_shape("w.nvfp4")?, vec![2, 8]);
        assert_eq!(st_store.tensor_shape("w.nvfp4")?, st_store.read_f32("w.nvfp4")?.0);
        assert!(matches!(
            st_store.tensor_shape("w.missing"),
            Err(InferError::InvalidArtifact(_))
        ));

        // 2. `.prism` container
        let prism_path = dir.path().join("shapes.prism");
        let prism_vals = vec![0.5f32; 15];
        write_prism_v2(
            &prism_path,
            &[PrismWriteTensor::F32 {
                name: "model.layers.0.self_attn.qkv_proj.weight".to_owned(),
                shape: vec![3, 5],
                data: &prism_vals,
            }],
        )?;
        let prism_store = SafeTensorsStore::open_file(&prism_path)?;
        assert_eq!(
            prism_store.tensor_shape("model.layers.0.self_attn.qkv_proj.weight")?,
            vec![3, 5]
        );
        assert!(matches!(
            prism_store.tensor_shape("missing.weight"),
            Err(InferError::InvalidArtifact(_))
        ));

        // 3. `.gguf` container (raw GGUF name + HF canonical alias)
        let gguf_path = dir.path().join("shapes.gguf");
        let mut buf = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen3");

        // Tensor: blk.0.attn_q.weight with GGUF dims [32, 4] -> HF shape [4, 32], Q8_0 (type 8)
        push_str(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        for _ in 0..4 {
            buf.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
            buf.extend(std::iter::repeat_n(2u8, 32));
        }
        std::fs::write(&gguf_path, &buf)?;

        let gguf_store = SafeTensorsStore::open_file(&gguf_path)?;
        assert_eq!(
            gguf_store.tensor_shape("blk.0.attn_q.weight")?,
            vec![4, 32]
        );
        assert_eq!(
            gguf_store.tensor_shape("model.layers.0.self_attn.q_proj.weight")?,
            vec![4, 32]
        );
        assert_eq!(
            gguf_store.tensor_shape("model.layers.0.self_attn.q_proj.weight")?,
            gguf_store
                .read_f32("model.layers.0.self_attn.q_proj.weight")?
                .0
        );
        assert!(matches!(
            gguf_store.tensor_shape("blk.99.attn_q.weight"),
            Err(InferError::InvalidArtifact(_))
        ));

        Ok(())
    }
}
