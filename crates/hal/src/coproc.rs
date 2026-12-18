//! Safe Rust runtime for multi-platform native NPU coprocessor plugins (`PrismCoprocVTable`, ABI 210).
//!
//! Dynamically probes `libprism_coproc_<backend>.{dylib,so}` / `prism_coproc_<backend>.dll`
//! at runtime without static NPU SDK linkage (accepting both ABI 210 and legacy ABI 200 plugins).
//! Per D2, dynamic MoE expert routing is strictly rejected by the workload admission guard;
//! only static-weight, enumerable-bucket workloads (`Embedding`, `Reranker`, `VisionEncoder`,
//! `DraftHead`, `DensePrefillBucket`) are admitted.

use std::ffi::{CString, c_char, c_int, c_void};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;
use prism_protocol::CoprocBackend;
use thiserror::Error;

use crate::HalError;
use crate::ffi::decode_c_str;

pub const PRISM_COPROC_ABI_VERSION: u32 = 210;
pub const PRISM_COPROC_ABI_VERSION_200: u32 = 200;
const PRISM_COPROC_MAX_BUCKETS: usize = 16;

pub const ALL_COPROC_BACKENDS: [CoprocBackend; 7] = [
    CoprocBackend::AppleAne,
    CoprocBackend::IntelNpu,
    CoprocBackend::AmdXdna,
    CoprocBackend::QualcommQnn,
    CoprocBackend::ArmEdgeNpu,
    CoprocBackend::RiscvNpu,
    CoprocBackend::WindowsMl,
];

const WORKLOAD_EMBEDDING: u32 = 0;
const WORKLOAD_RERANKER: u32 = 1;
const WORKLOAD_VISION_ENCODER: u32 = 2;
const WORKLOAD_DRAFT_HEAD: u32 = 3;
const WORKLOAD_DENSE_PREFILL_BUCKET: u32 = 4;
const WORKLOAD_DYNAMIC_MOE_ROUTING: u32 = 0x7FFF_FFFF;

pub const COPROC_QUANT_FP16: u32 = 1 << 0;
pub const COPROC_QUANT_INT8: u32 = 1 << 1;
pub const COPROC_QUANT_INT4: u32 = 1 << 2;
pub const COPROC_QUANT_BLOCK_FP16: u32 = 1 << 3;
pub const COPROC_QUANT_BF16: u32 = 1 << 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CoprocWorkloadKind {
    Embedding = WORKLOAD_EMBEDDING,
    Reranker = WORKLOAD_RERANKER,
    VisionEncoder = WORKLOAD_VISION_ENCODER,
    DraftHead = WORKLOAD_DRAFT_HEAD,
    DensePrefillBucket = WORKLOAD_DENSE_PREFILL_BUCKET,
    /// Explicitly forbidden on static-graph NPUs per D2.
    DynamicMoeRouting = WORKLOAD_DYNAMIC_MOE_ROUTING,
}

impl CoprocWorkloadKind {
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn is_static_npu_eligible(self) -> bool {
        !matches!(self, Self::DynamicMoeRouting)
    }
}

/// Workload admission request validated before static bucket compilation or dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoprocWorkloadRequest {
    pub workload: CoprocWorkloadKind,
    pub bucket_m: u32,
    pub has_dynamic_moe_routing: bool,
}

impl CoprocWorkloadRequest {
    #[must_use]
    pub const fn new(workload: CoprocWorkloadKind, bucket_m: u32) -> Self {
        Self {
            workload,
            bucket_m,
            has_dynamic_moe_routing: matches!(workload, CoprocWorkloadKind::DynamicMoeRouting),
        }
    }

    #[must_use]
    pub const fn with_dynamic_moe_routing(mut self, has_dynamic_moe: bool) -> Self {
        self.has_dynamic_moe_routing = has_dynamic_moe;
        self
    }
}

/// Typed admission & execution error for NPU coprocessors.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoprocError {
    #[error("NPU rejected dynamic MoE routing per D2: {reason}")]
    DynamicMoeRoutingForbidden { reason: String },
    #[error("invalid NPU workload specification: {0}")]
    InvalidWorkload(String),
    #[error(
        "NPU backend {backend:?} does not support static bucket M={bucket_m} (supported: {supported:?})"
    )]
    UnsupportedBucketShape {
        backend: CoprocBackend,
        bucket_m: u32,
        supported: Vec<u32>,
    },
    #[error("no NPU coprocessor plugin loaded (graceful CPU/GPU fallback active)")]
    NoPluginLoaded,
    #[error("NPU plugin ABI version mismatch: expected {expected}, got {actual}")]
    AbiMismatch { expected: u32, actual: u32 },
    #[error("NPU plugin operation `{op}` failed with status {code}")]
    BackendFailed { op: &'static str, code: i32 },
}

impl From<CoprocError> for HalError {
    fn from(err: CoprocError) -> Self {
        match err {
            CoprocError::NoPluginLoaded => Self::Unavailable(err.to_string()),
            CoprocError::DynamicMoeRoutingForbidden { .. }
            | CoprocError::InvalidWorkload(_)
            | CoprocError::UnsupportedBucketShape { .. } => Self::InvalidArgument(err.to_string()),
            CoprocError::AbiMismatch { .. } => Self::Unavailable(err.to_string()),
            CoprocError::BackendFailed { .. } => Self::KernelFailed(err.to_string()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoprocCaps {
    pub abi_version: u32,
    pub backend: CoprocBackend,
    pub peak_tops_int8: f32,
    pub peak_tflops_fp16: f32,
    pub shared_mem_budget_bytes: u64,
    pub supports_zero_copy_shared_buf: bool,
    pub supports_async_events: bool,
    pub supported_quant_mask: u32,
    pub bucket_m_shapes: Vec<u32>,
    pub numa_node: u32,
    pub device_name: String,
    pub driver_version: String,
}

#[derive(Debug, Clone)]
pub struct CoprocCompileSpec<'a> {
    pub workload: CoprocWorkloadKind,
    pub bucket_m: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub quant_bits: u32,
    pub has_dynamic_moe_routing: bool,
    pub cache_dir: Option<&'a Path>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrismCoprocCapsRaw {
    pub abi_version: u32,
    pub backend_kind: u32,
    pub peak_tops_int8: f32,
    pub peak_tflops_fp16: f32,
    pub shared_mem_budget_bytes: u64,
    pub supports_zero_copy_shared_buf: u32,
    pub supports_async_events: u32,
    pub supported_quant_mask: u32,
    pub num_buckets: u32,
    pub bucket_m_shapes: [u32; PRISM_COPROC_MAX_BUCKETS],
    pub numa_node: u32,
    pub reserved: u32,
    pub device_name: [c_char; 128],
    pub driver_version: [c_char; 64],
}

impl Default for PrismCoprocCapsRaw {
    fn default() -> Self {
        Self {
            abi_version: 0,
            backend_kind: 0,
            peak_tops_int8: 0.0,
            peak_tflops_fp16: 0.0,
            shared_mem_budget_bytes: 0,
            supports_zero_copy_shared_buf: 0,
            supports_async_events: 0,
            supported_quant_mask: 0,
            num_buckets: 0,
            bucket_m_shapes: [0; PRISM_COPROC_MAX_BUCKETS],
            numa_node: 0,
            reserved: 0,
            device_name: [0; 128],
            driver_version: [0; 64],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrismCoprocCompileDescRaw {
    pub workload_kind: u32,
    pub bucket_m: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub quant_bits: u32,
    pub reserved: u32,
    pub weight_blob: *const c_void,
    pub weight_bytes: usize,
    pub cache_dir: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrismCoprocSubmitDescRaw {
    pub graph_handle: u64,
    pub workload_kind: u32,
    pub bucket_m: u32,
    pub input_ptr: *const c_void,
    pub input_bytes: usize,
    pub output_ptr: *mut c_void,
    pub output_bytes: usize,
    pub wait_event_handle: u64,
    pub out_signal_event: *mut u64,
}

pub type RegisterSharedBufFn =
    unsafe extern "C" fn(*const c_void, usize, *mut u64) -> c_int;
pub type UnregisterSharedBufFn = unsafe extern "C" fn(u64);

#[repr(C)]
pub(crate) struct PrismCoprocVTableBaseRaw {
    pub abi_version: u32,
    pub backend_kind: u32,
    pub probe: Option<unsafe extern "C" fn(*mut PrismCoprocCapsRaw) -> c_int>,
    pub compile_static_bucket:
        Option<unsafe extern "C" fn(*const PrismCoprocCompileDescRaw, *mut u64) -> c_int>,
    pub submit_async: Option<unsafe extern "C" fn(*const PrismCoprocSubmitDescRaw) -> c_int>,
    pub await_event: Option<unsafe extern "C" fn(u64, u64) -> c_int>,
    pub destroy_graph: Option<unsafe extern "C" fn(u64)>,
}

#[repr(C)]
pub(crate) struct PrismCoprocVTableRaw {
    pub abi_version: u32,
    pub backend_kind: u32,
    pub probe: Option<unsafe extern "C" fn(*mut PrismCoprocCapsRaw) -> c_int>,
    pub compile_static_bucket:
        Option<unsafe extern "C" fn(*const PrismCoprocCompileDescRaw, *mut u64) -> c_int>,
    pub submit_async: Option<unsafe extern "C" fn(*const PrismCoprocSubmitDescRaw) -> c_int>,
    pub await_event: Option<unsafe extern "C" fn(u64, u64) -> c_int>,
    pub destroy_graph: Option<unsafe extern "C" fn(u64)>,
    pub register_shared_buffer: Option<RegisterSharedBufFn>,
    pub unregister_shared_buffer: Option<UnregisterSharedBufFn>,
}

struct LoadedCoprocPlugin {
    vtable: *const PrismCoprocVTableBaseRaw,
    register_shared_buffer: Option<RegisterSharedBufFn>,
    unregister_shared_buffer: Option<UnregisterSharedBufFn>,
    caps: CoprocCaps,
    _lib: Option<Library>,
}

// SAFETY: Plugin C-ABI vtables point to static/immutable structs loaded for the
// lifetime of `_lib`; operations serialize or are thread-safe per ABI contract.
unsafe impl Send for LoadedCoprocPlugin {}
unsafe impl Sync for LoadedCoprocPlugin {}

impl LoadedCoprocPlugin {
    fn vtable(&self) -> Option<&PrismCoprocVTableBaseRaw> {
        unsafe { self.vtable.as_ref() }
    }
}

/// RAII handle to a zero-copy host buffer registered on an ABI 210 NPU coprocessor plugin.
///
/// Bound to the lifetime `'a` of the backing host slice so it cannot outlive its memory.
pub struct CoprocSharedBuffer<'a> {
    plugin: Arc<LoadedCoprocPlugin>,
    handle: u64,
    byte_len: usize,
    _backing: PhantomData<&'a [u8]>,
}

impl CoprocSharedBuffer<'_> {
    #[must_use]
    pub const fn handle(&self) -> u64 {
        self.handle
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }
}

impl std::fmt::Debug for CoprocSharedBuffer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoprocSharedBuffer")
            .field("handle", &self.handle)
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

impl Drop for CoprocSharedBuffer<'_> {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(unreg_fn) = self.plugin.unregister_shared_buffer
        {
            unsafe { unreg_fn(self.handle) };
        }
    }
}

/// RAII handle to a compiled static-bucket graph resident on the NPU coprocessor.
pub struct CoprocCompiledGraph {
    plugin: Arc<LoadedCoprocPlugin>,
    handle: u64,
    workload: CoprocWorkloadKind,
    bucket_m: u32,
}

impl CoprocCompiledGraph {
    #[must_use]
    pub const fn handle(&self) -> u64 {
        self.handle
    }

    #[must_use]
    pub const fn workload(&self) -> CoprocWorkloadKind {
        self.workload
    }

    #[must_use]
    pub const fn bucket_m(&self) -> u32 {
        self.bucket_m
    }
}

impl std::fmt::Debug for CoprocCompiledGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoprocCompiledGraph")
            .field("handle", &self.handle)
            .field("workload", &self.workload)
            .field("bucket_m", &self.bucket_m)
            .finish()
    }
}

impl Drop for CoprocCompiledGraph {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(vt) = self.plugin.vtable()
            && let Some(destroy_fn) = vt.destroy_graph
        {
            unsafe { destroy_fn(self.handle) };
        }
    }
}

/// Safe multi-platform NPU coprocessor runtime with dynamic plugin loading and graceful fallback.
#[derive(Clone)]
pub struct CoprocRuntime {
    plugin: Option<Arc<LoadedCoprocPlugin>>,
}

impl std::fmt::Debug for CoprocRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoprocRuntime")
            .field("available", &self.is_available())
            .field("caps", &self.caps())
            .finish()
    }
}

impl Default for CoprocRuntime {
    fn default() -> Self {
        Self::unavailable()
    }
}

impl CoprocRuntime {
    /// Returns a zero-overhead inactive runtime representing absent NPU hardware/plugins.
    #[must_use]
    pub const fn unavailable() -> Self {
        Self { plugin: None }
    }

    /// Returns `true` when an NPU plugin is loaded, probed, and ready for static-bucket offload.
    #[must_use]
    pub const fn is_available(&self) -> bool {
        self.plugin.is_some()
    }

    #[must_use]
    pub fn caps(&self) -> Option<&CoprocCaps> {
        self.plugin.as_ref().map(|p| &p.caps)
    }

    #[must_use]
    pub fn backend(&self) -> Option<CoprocBackend> {
        self.caps().map(|c| c.backend)
    }

    /// Computes the canonical shared-library path for `backend` inside `plugin_dir`.
    #[must_use]
    pub fn plugin_filename(backend: CoprocBackend) -> String {
        let slug = backend.as_str();
        if cfg!(target_os = "windows") {
            format!("prism_coproc_{slug}.dll")
        } else if cfg!(target_os = "macos") {
            format!("libprism_coproc_{slug}.dylib")
        } else {
            format!("libprism_coproc_{slug}.so")
        }
    }

    /// Returns candidate dynamic plugin filenames for `backend` on the target OS.
    #[must_use]
    pub fn plugin_candidate_filenames(backend: CoprocBackend) -> Vec<String> {
        let slug = backend.as_str();
        if cfg!(target_os = "windows") {
            vec![
                format!("prism_coproc_{slug}.dll"),
                format!("libprism_coproc_{slug}.dll"),
            ]
        } else if cfg!(target_os = "macos") {
            vec![format!("libprism_coproc_{slug}.dylib")]
        } else {
            vec![format!("libprism_coproc_{slug}.so")]
        }
    }

    /// Dynamically attempts to load `libprism_coproc_<backend>.{dylib,so}` / `prism_coproc_<backend>.dll`.
    /// Returns `None` with zero overhead when the plugin binary or device is absent.
    #[must_use]
    pub fn try_load(backend: CoprocBackend, plugin_dir: Option<&Path>) -> Option<Self> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let dir = plugin_dir.or(exe_dir.as_deref())?;
        Self::try_load_checked_in_dirs(backend, &[dir]).1.ok()
    }

    pub(crate) fn try_load_checked_in_dirs(
        backend: CoprocBackend,
        search_dirs: &[&Path],
    ) -> (Option<PathBuf>, Result<Self, String>) {
        let filenames = Self::plugin_candidate_filenames(backend);
        let mut found: Option<PathBuf> = None;
        for dir in search_dirs {
            for name in &filenames {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    found = Some(candidate);
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        let Some(candidate) = found else {
            return (
                None,
                Err(format!(
                    "NPU plugin for {backend:?} not found (checked {})",
                    filenames.join(", ")
                )),
            );
        };
        let lib = match unsafe { Library::new(&candidate) } {
            Ok(lib) => lib,
            Err(err) => {
                return (
                    Some(candidate.clone()),
                    Err(format!(
                        "failed to load NPU plugin {}: {err}",
                        candidate.display()
                    )),
                );
            }
        };
        let raw_ptr = match unsafe {
            lib.get::<unsafe extern "C" fn() -> *const PrismCoprocVTableRaw>(
                b"prism_coproc_plugin_vtable\0",
            )
        } {
            Ok(sym) => unsafe { sym() },
            Err(err) => {
                return (
                    Some(candidate.clone()),
                    Err(format!(
                        "NPU plugin {} missing prism_coproc_plugin_vtable: {err}",
                        candidate.display()
                    )),
                );
            }
        };
        let res = Self::from_raw_vtable(raw_ptr, Some(backend), Some(lib))
            .map_err(|err| format!("NPU plugin {} probe failed: {err}", candidate.display()));
        (Some(candidate), res)
    }

    /// Tries `preferred` backends in order, gracefully falling back to [`Self::unavailable`] if none load.
    #[must_use]
    pub fn load_or_fallback(preferred: &[CoprocBackend], plugin_dir: Option<&Path>) -> Self {
        for &backend in preferred {
            if let Some(rt) = Self::try_load(backend, plugin_dir) {
                return rt;
            }
        }
        Self::unavailable()
    }

    /// Probes all platform-relevant NPU backends without failing when none are present.
    #[must_use]
    pub fn probe_available(plugin_dir: Option<&Path>) -> Vec<Self> {
        let order: &[CoprocBackend] = if cfg!(target_os = "macos") {
            &[CoprocBackend::AppleAne]
        } else if cfg!(target_os = "windows") {
            &[
                CoprocBackend::IntelNpu,
                CoprocBackend::AmdXdna,
                CoprocBackend::QualcommQnn,
                CoprocBackend::WindowsMl,
            ]
        } else {
            &[
                CoprocBackend::IntelNpu,
                CoprocBackend::AmdXdna,
                CoprocBackend::QualcommQnn,
                CoprocBackend::ArmEdgeNpu,
                CoprocBackend::RiscvNpu,
            ]
        };
        order
            .iter()
            .filter_map(|&backend| Self::try_load(backend, plugin_dir))
            .collect()
    }

    pub(crate) fn from_raw_vtable(
        raw_ptr: *const PrismCoprocVTableRaw,
        expected_backend: Option<CoprocBackend>,
        lib: Option<Library>,
    ) -> Result<Self, CoprocError> {
        Self::from_raw_base_vtable(raw_ptr.cast::<PrismCoprocVTableBaseRaw>(), expected_backend, lib)
    }

    pub(crate) fn from_raw_base_vtable(
        base_ptr: *const PrismCoprocVTableBaseRaw,
        expected_backend: Option<CoprocBackend>,
        lib: Option<Library>,
    ) -> Result<Self, CoprocError> {
        let vt = unsafe { base_ptr.as_ref() }.ok_or(CoprocError::NoPluginLoaded)?;
        if vt.abi_version != PRISM_COPROC_ABI_VERSION
            && vt.abi_version != PRISM_COPROC_ABI_VERSION_200
        {
            return Err(CoprocError::AbiMismatch {
                expected: PRISM_COPROC_ABI_VERSION,
                actual: vt.abi_version,
            });
        }
        let probe_fn = vt
            .probe
            .ok_or(CoprocError::BackendFailed { op: "probe", code: -1 })?;
        if vt.compile_static_bucket.is_none()
            || vt.submit_async.is_none()
            || vt.await_event.is_none()
            || vt.destroy_graph.is_none()
        {
            return Err(CoprocError::BackendFailed {
                op: "vtable_validate",
                code: -1,
            });
        }
        let mut raw_caps = PrismCoprocCapsRaw::default();
        let rc = unsafe { probe_fn(&mut raw_caps) };
        if rc != 0 {
            return Err(CoprocError::BackendFailed { op: "probe", code: rc });
        }
        if raw_caps.abi_version != vt.abi_version {
            return Err(CoprocError::AbiMismatch {
                expected: vt.abi_version,
                actual: raw_caps.abi_version,
            });
        }
        let (register_shared_buffer, unregister_shared_buffer) =
            if vt.abi_version >= PRISM_COPROC_ABI_VERSION {
                let vt210 = unsafe { &*base_ptr.cast::<PrismCoprocVTableRaw>() };
                (vt210.register_shared_buffer, vt210.unregister_shared_buffer)
            } else {
                (None, None)
            };
        let backend = decode_coproc_backend_kind(raw_caps.backend_kind)
            .ok_or_else(|| CoprocError::InvalidWorkload(format!("unknown coproc backend kind {}", raw_caps.backend_kind)))?;
        if let Some(expected) = expected_backend
            && backend != expected
        {
            return Err(CoprocError::InvalidWorkload(format!(
                "coproc backend mismatch: expected {expected:?}, got {backend:?}"
            )));
        }
        let bucket_count = (raw_caps.num_buckets as usize).min(PRISM_COPROC_MAX_BUCKETS);
        let bucket_m_shapes = raw_caps.bucket_m_shapes[..bucket_count]
            .iter()
            .copied()
            .filter(|&m| m > 0)
            .collect();
        let caps = CoprocCaps {
            abi_version: raw_caps.abi_version,
            backend,
            peak_tops_int8: raw_caps.peak_tops_int8,
            peak_tflops_fp16: raw_caps.peak_tflops_fp16,
            shared_mem_budget_bytes: raw_caps.shared_mem_budget_bytes,
            supports_zero_copy_shared_buf: raw_caps.supports_zero_copy_shared_buf != 0,
            supports_async_events: raw_caps.supports_async_events != 0,
            supported_quant_mask: raw_caps.supported_quant_mask,
            bucket_m_shapes,
            numa_node: raw_caps.numa_node,
            device_name: decode_c_str(&raw_caps.device_name, backend.as_str()),
            driver_version: decode_c_str(&raw_caps.driver_version, "0"),
        };
        Ok(Self {
            plugin: Some(Arc::new(LoadedCoprocPlugin {
                vtable: base_ptr,
                register_shared_buffer,
                unregister_shared_buffer,
                caps,
                _lib: lib,
            })),
        })
    }

    /// Returns `true` when this ABI 210 NPU plugin exports `register_shared_buffer`.
    #[must_use]
    pub fn supports_shared_buffer_registration(&self) -> bool {
        self.plugin
            .as_ref()
            .is_some_and(|p| p.register_shared_buffer.is_some())
    }

    /// Registers a host buffer for zero-copy NPU sharing (`ABI 210+`).
    pub fn register_shared_buffer<'a>(
        &self,
        host_bytes: &'a [u8],
    ) -> Result<CoprocSharedBuffer<'a>, CoprocError> {
        if host_bytes.is_empty() {
            return Err(CoprocError::InvalidWorkload(
                "register_shared_buffer requires non-empty slice".to_owned(),
            ));
        }
        let plugin = self.plugin.as_ref().ok_or(CoprocError::NoPluginLoaded)?;
        let reg_fn = plugin.register_shared_buffer.ok_or(CoprocError::BackendFailed {
            op: "register_shared_buffer",
            code: -2,
        })?;
        let mut handle: u64 = 0;
        let rc = unsafe {
            reg_fn(
                host_bytes.as_ptr().cast::<c_void>(),
                host_bytes.len(),
                &raw mut handle,
            )
        };
        if rc != 0 || handle == 0 {
            return Err(CoprocError::BackendFailed {
                op: "register_shared_buffer",
                code: rc,
            });
        }
        Ok(CoprocSharedBuffer {
            plugin: Arc::clone(plugin),
            handle,
            byte_len: host_bytes.len(),
            _backing: PhantomData,
        })
    }

    /// Strict D2 workload admission guard: rejects any dynamic MoE routing and invalid/unsupported buckets.
    pub fn admit_workload(
        &self,
        workload: CoprocWorkloadKind,
        bucket_m: u32,
    ) -> Result<(), CoprocError> {
        self.admit_workload_request(&CoprocWorkloadRequest::new(workload, bucket_m))
    }

    /// Strict D2 workload admission guard with explicit dynamic-MoE flag inspection.
    pub fn admit_workload_request(&self, req: &CoprocWorkloadRequest) -> Result<(), CoprocError> {
        if req.has_dynamic_moe_routing || !req.workload.is_static_npu_eligible() {
            return Err(CoprocError::DynamicMoeRoutingForbidden {
                reason: "NPU coprocessor only accepts fixed-weight, static-bucket workloads (D2)"
                    .to_owned(),
            });
        }
        if req.bucket_m == 0 {
            return Err(CoprocError::InvalidWorkload(
                "static bucket_m must be non-zero".to_owned(),
            ));
        }
        let plugin = self.plugin.as_ref().ok_or(CoprocError::NoPluginLoaded)?;
        if !plugin.caps.bucket_m_shapes.is_empty()
            && !plugin.caps.bucket_m_shapes.contains(&req.bucket_m)
        {
            return Err(CoprocError::UnsupportedBucketShape {
                backend: plugin.caps.backend,
                bucket_m: req.bucket_m,
                supported: plugin.caps.bucket_m_shapes.clone(),
            });
        }
        Ok(())
    }

    /// Compiles or loads a static-bucket NPU graph after passing D2 workload admission checks.
    pub fn compile_static_bucket(
        &self,
        spec: &CoprocCompileSpec<'_>,
        weights: &[u8],
    ) -> Result<CoprocCompiledGraph, CoprocError> {
        let req = CoprocWorkloadRequest::new(spec.workload, spec.bucket_m)
            .with_dynamic_moe_routing(spec.has_dynamic_moe_routing);
        self.admit_workload_request(&req)?;
        if weights.is_empty() || spec.hidden_size == 0 || spec.intermediate_size == 0 {
            return Err(CoprocError::InvalidWorkload(
                "compile_static_bucket requires non-empty weights and non-zero dims".to_owned(),
            ));
        }
        let plugin = self.plugin.as_ref().ok_or(CoprocError::NoPluginLoaded)?;
        let vt = plugin
            .vtable()
            .ok_or(CoprocError::BackendFailed { op: "compile_static_bucket", code: -1 })?;
        let compile_fn = vt
            .compile_static_bucket
            .ok_or(CoprocError::BackendFailed { op: "compile_static_bucket", code: -1 })?;
        let cache_cstr = match spec.cache_dir {
            Some(p) => {
                let s = p.to_str().ok_or_else(|| {
                    CoprocError::InvalidWorkload("non-UTF-8 cache_dir path".to_owned())
                })?;
                Some(CString::new(s).map_err(|_| {
                    CoprocError::InvalidWorkload("interior NUL byte in cache_dir".to_owned())
                })?)
            }
            None => None,
        };
        let desc = PrismCoprocCompileDescRaw {
            workload_kind: spec.workload.as_raw(),
            bucket_m: spec.bucket_m,
            hidden_size: spec.hidden_size,
            intermediate_size: spec.intermediate_size,
            quant_bits: spec.quant_bits,
            reserved: 0,
            weight_blob: weights.as_ptr().cast::<c_void>(),
            weight_bytes: weights.len(),
            cache_dir: cache_cstr.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        };
        let mut handle: u64 = 0;
        let rc = unsafe { compile_fn(&desc, &mut handle) };
        if rc != 0 || handle == 0 {
            return Err(CoprocError::BackendFailed {
                op: "compile_static_bucket",
                code: rc,
            });
        }
        Ok(CoprocCompiledGraph {
            plugin: Arc::clone(plugin),
            handle,
            workload: spec.workload,
            bucket_m: spec.bucket_m,
        })
    }

    /// Submits an asynchronous static-bucket execution on a compiled NPU graph.
    pub fn submit_async(
        &self,
        graph: &CoprocCompiledGraph,
        input: &[u8],
        output: &mut [u8],
        wait_event_handle: u64,
    ) -> Result<u64, CoprocError> {
        self.admit_workload(graph.workload, graph.bucket_m)?;
        if input.is_empty() || output.is_empty() {
            return Err(CoprocError::InvalidWorkload(
                "submit_async requires non-empty input and output buffers".to_owned(),
            ));
        }
        let plugin = self.plugin.as_ref().ok_or(CoprocError::NoPluginLoaded)?;
        if !Arc::ptr_eq(plugin, &graph.plugin) {
            return Err(CoprocError::InvalidWorkload(
                "CoprocCompiledGraph belongs to a different CoprocRuntime".to_owned(),
            ));
        }
        let vt = plugin
            .vtable()
            .ok_or(CoprocError::BackendFailed { op: "submit_async", code: -1 })?;
        let submit_fn = vt
            .submit_async
            .ok_or(CoprocError::BackendFailed { op: "submit_async", code: -1 })?;
        let mut signal_event: u64 = 0;
        let desc = PrismCoprocSubmitDescRaw {
            graph_handle: graph.handle,
            workload_kind: graph.workload.as_raw(),
            bucket_m: graph.bucket_m,
            input_ptr: input.as_ptr().cast::<c_void>(),
            input_bytes: input.len(),
            output_ptr: output.as_mut_ptr().cast::<c_void>(),
            output_bytes: output.len(),
            wait_event_handle,
            out_signal_event: &mut signal_event,
        };
        let rc = unsafe { submit_fn(&desc) };
        if rc != 0 {
            return Err(CoprocError::BackendFailed {
                op: "submit_async",
                code: rc,
            });
        }
        Ok(signal_event)
    }

    /// Waits for an NPU async completion event up to `timeout_ns`.
    pub fn await_event(&self, event_handle: u64, timeout_ns: u64) -> Result<(), CoprocError> {
        let plugin = self.plugin.as_ref().ok_or(CoprocError::NoPluginLoaded)?;
        let vt = plugin
            .vtable()
            .ok_or(CoprocError::BackendFailed { op: "await_event", code: -1 })?;
        let await_fn = vt
            .await_event
            .ok_or(CoprocError::BackendFailed { op: "await_event", code: -1 })?;
        let rc = unsafe { await_fn(event_handle, timeout_ns) };
        if rc != 0 {
            return Err(CoprocError::BackendFailed {
                op: "await_event",
                code: rc,
            });
        }
        Ok(())
    }
}

#[must_use]
pub const fn decode_coproc_backend_kind(kind: u32) -> Option<CoprocBackend> {
    match kind {
        0 => Some(CoprocBackend::AppleAne),
        1 => Some(CoprocBackend::IntelNpu),
        2 => Some(CoprocBackend::AmdXdna),
        3 => Some(CoprocBackend::QualcommQnn),
        4 => Some(CoprocBackend::ArmEdgeNpu),
        5 => Some(CoprocBackend::RiscvNpu),
        6 => Some(CoprocBackend::WindowsMl),
        _ => None,
    }
}

#[must_use]
pub const fn encode_coproc_backend_kind(backend: CoprocBackend) -> u32 {
    match backend {
        CoprocBackend::AppleAne => 0,
        CoprocBackend::IntelNpu => 1,
        CoprocBackend::AmdXdna => 2,
        CoprocBackend::QualcommQnn => 3,
        CoprocBackend::ArmEdgeNpu => 4,
        CoprocBackend::RiscvNpu => 5,
        CoprocBackend::WindowsMl => 6,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use prism_protocol::CoprocBackend;

    use super::{
        ALL_COPROC_BACKENDS, COPROC_QUANT_FP16, COPROC_QUANT_INT8, CoprocCompileSpec, CoprocError,
        CoprocRuntime, CoprocWorkloadKind, CoprocWorkloadRequest, PRISM_COPROC_ABI_VERSION,
        PRISM_COPROC_ABI_VERSION_200, PRISM_COPROC_MAX_BUCKETS, PrismCoprocCapsRaw,
        PrismCoprocCompileDescRaw, PrismCoprocSubmitDescRaw, PrismCoprocVTableBaseRaw,
        PrismCoprocVTableRaw, decode_coproc_backend_kind, encode_coproc_backend_kind,
    };

    static MOCK_DESTROY_COUNT: AtomicUsize = AtomicUsize::new(0);
    static MOCK_SHARED_REG_COUNT: AtomicUsize = AtomicUsize::new(0);
    static MOCK_SHARED_UNREG_COUNT: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn mock_probe_with_abi(
        out_caps: *mut PrismCoprocCapsRaw,
        abi: u32,
    ) -> std::ffi::c_int {
        let Some(caps) = (unsafe { out_caps.as_mut() }) else {
            return -1;
        };
        caps.abi_version = abi;
        caps.backend_kind = encode_coproc_backend_kind(CoprocBackend::AppleAne);
        caps.peak_tops_int8 = 38.0;
        caps.peak_tflops_fp16 = 19.0;
        caps.shared_mem_budget_bytes = 512 * 1024 * 1024;
        caps.supports_zero_copy_shared_buf = 1;
        caps.supports_async_events = 1;
        caps.supported_quant_mask = COPROC_QUANT_FP16 | COPROC_QUANT_INT8;
        caps.num_buckets = 3;
        caps.bucket_m_shapes[0] = 1;
        caps.bucket_m_shapes[1] = 64;
        caps.bucket_m_shapes[2] = 256;
        let name = b"Mock Apple Neural Engine\0";
        for (i, &b) in name.iter().enumerate() {
            caps.device_name[i] = std::ffi::c_char::from_ne_bytes([b]);
        }
        0
    }

    unsafe extern "C" fn mock_probe(out_caps: *mut PrismCoprocCapsRaw) -> std::ffi::c_int {
        unsafe { mock_probe_with_abi(out_caps, PRISM_COPROC_ABI_VERSION) }
    }

    unsafe extern "C" fn mock_probe_abi200(out_caps: *mut PrismCoprocCapsRaw) -> std::ffi::c_int {
        unsafe { mock_probe_with_abi(out_caps, PRISM_COPROC_ABI_VERSION_200) }
    }

    unsafe extern "C" fn mock_register_shared(
        host_ptr: *const std::ffi::c_void,
        bytes: usize,
        out_handle: *mut u64,
    ) -> std::ffi::c_int {
        if host_ptr.is_null() || bytes == 0 || out_handle.is_null() {
            return -1;
        }
        MOCK_SHARED_REG_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { *out_handle = 555 };
        0
    }

    unsafe extern "C" fn mock_unregister_shared(handle: u64) {
        if handle == 555 {
            MOCK_SHARED_UNREG_COUNT.fetch_add(1, Ordering::Relaxed);
        }
    }

    unsafe extern "C" fn mock_compile(
        desc: *const PrismCoprocCompileDescRaw,
        out_handle: *mut u64,
    ) -> std::ffi::c_int {
        let Some(d) = (unsafe { desc.as_ref() }) else {
            return -1;
        };
        if d.workload_kind == CoprocWorkloadKind::DynamicMoeRouting.as_raw() {
            return -42;
        }
        unsafe { *out_handle = 77 };
        0
    }

    unsafe extern "C" fn mock_submit(desc: *const PrismCoprocSubmitDescRaw) -> std::ffi::c_int {
        let Some(d) = (unsafe { desc.as_ref() }) else {
            return -1;
        };
        if d.graph_handle != 77 || d.input_bytes == 0 || d.output_bytes < d.input_bytes {
            return -2;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                d.input_ptr.cast::<u8>(),
                d.output_ptr.cast::<u8>(),
                d.input_bytes,
            );
            if !d.out_signal_event.is_null() {
                *d.out_signal_event = 9001;
            }
        }
        0
    }

    unsafe extern "C" fn mock_await(event_handle: u64, _timeout_ns: u64) -> std::ffi::c_int {
        if event_handle == 9001 { 0 } else { -3 }
    }

    unsafe extern "C" fn mock_destroy(_handle: u64) {
        MOCK_DESTROY_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    static MOCK_VTABLE: PrismCoprocVTableRaw = PrismCoprocVTableRaw {
        abi_version: PRISM_COPROC_ABI_VERSION,
        backend_kind: 0,
        probe: Some(mock_probe),
        compile_static_bucket: Some(mock_compile),
        submit_async: Some(mock_submit),
        await_event: Some(mock_await),
        destroy_graph: Some(mock_destroy),
        register_shared_buffer: Some(mock_register_shared),
        unregister_shared_buffer: Some(mock_unregister_shared),
    };

    static MOCK_VTABLE_ABI200: PrismCoprocVTableBaseRaw = PrismCoprocVTableBaseRaw {
        abi_version: PRISM_COPROC_ABI_VERSION_200,
        backend_kind: 0,
        probe: Some(mock_probe_abi200),
        compile_static_bucket: Some(mock_compile),
        submit_async: Some(mock_submit),
        await_event: Some(mock_await),
        destroy_graph: Some(mock_destroy),
    };

    static BAD_ABI_VTABLE: PrismCoprocVTableRaw = PrismCoprocVTableRaw {
        abi_version: 999,
        backend_kind: 0,
        probe: Some(mock_probe),
        compile_static_bucket: Some(mock_compile),
        submit_async: Some(mock_submit),
        await_event: Some(mock_await),
        destroy_graph: Some(mock_destroy),
        register_shared_buffer: None,
        unregister_shared_buffer: None,
    };

    #[test]
    fn missing_plugin_falls_back_gracefully_and_rejects_dynamic_moe()
    -> Result<(), Box<dyn std::error::Error>> {
        let missing_dir = Path::new("/nonexistent-prism-coproc-dir");
        assert!(CoprocRuntime::try_load(CoprocBackend::AppleAne, Some(missing_dir)).is_none());

        let rt = CoprocRuntime::load_or_fallback(
            &[CoprocBackend::AppleAne, CoprocBackend::IntelNpu],
            Some(missing_dir),
        );
        assert!(!rt.is_available());
        assert!(rt.caps().is_none());
        assert!(rt.backend().is_none());

        // Even with no plugin loaded, dynamic MoE must fail with DynamicMoeRoutingForbidden.
        let moe_err = rt.admit_workload(CoprocWorkloadKind::DynamicMoeRouting, 64);
        assert!(matches!(
            moe_err,
            Err(CoprocError::DynamicMoeRoutingForbidden { .. })
        ));
        let req_err = rt.admit_workload_request(
            &CoprocWorkloadRequest::new(CoprocWorkloadKind::DensePrefillBucket, 64)
                .with_dynamic_moe_routing(true),
        );
        assert!(matches!(
            req_err,
            Err(CoprocError::DynamicMoeRoutingForbidden { .. })
        ));

        // Legal static workload when no plugin is present yields clean NoPluginLoaded fallback signal.
        assert!(matches!(
            rt.admit_workload(CoprocWorkloadKind::Embedding, 64),
            Err(CoprocError::NoPluginLoaded)
        ));
        assert!(CoprocRuntime::probe_available(Some(missing_dir)).is_empty());
        Ok(())
    }

    #[test]
    fn backend_kind_roundtrip_and_abi_mismatch_guard() -> Result<(), Box<dyn std::error::Error>> {
        let all = [
            CoprocBackend::AppleAne,
            CoprocBackend::IntelNpu,
            CoprocBackend::AmdXdna,
            CoprocBackend::QualcommQnn,
            CoprocBackend::ArmEdgeNpu,
            CoprocBackend::RiscvNpu,
            CoprocBackend::WindowsMl,
        ];
        for b in all {
            let code = encode_coproc_backend_kind(b);
            assert_eq!(decode_coproc_backend_kind(code), Some(b));
            let fname = CoprocRuntime::plugin_filename(b);
            assert!(fname.contains(b.as_str()));
        }
        assert_eq!(decode_coproc_backend_kind(99), None);

        assert_eq!(PRISM_COPROC_ABI_VERSION, 210);
        assert_eq!(ALL_COPROC_BACKENDS.len(), 7);
        let err = CoprocRuntime::from_raw_vtable(&BAD_ABI_VTABLE, None, None);
        assert!(matches!(
            err,
            Err(CoprocError::AbiMismatch {
                expected: 210,
                actual: 999
            })
        ));
        assert_eq!(PRISM_COPROC_MAX_BUCKETS, 16);

        // Legacy ABI 200 vtable remains backward-compatible and skips 210 shared-buffer slots.
        let legacy_rt = CoprocRuntime::from_raw_base_vtable(
            &MOCK_VTABLE_ABI200,
            Some(CoprocBackend::AppleAne),
            None,
        )?;
        assert!(legacy_rt.is_available());
        assert!(!legacy_rt.supports_shared_buffer_registration());
        assert_eq!(legacy_rt.caps().ok_or("caps")?.abi_version, 200);
        Ok(())
    }

    #[test]
    fn coproc_runtime_lifecycle_enforces_d2_and_runs_async_bucket()
    -> Result<(), Box<dyn std::error::Error>> {
        let before_destroys = MOCK_DESTROY_COUNT.load(Ordering::Relaxed);
        let rt = CoprocRuntime::from_raw_vtable(&MOCK_VTABLE, Some(CoprocBackend::AppleAne), None)?;
        assert!(rt.is_available());
        let caps = rt.caps().ok_or("expected caps")?;
        assert_eq!(caps.backend, CoprocBackend::AppleAne);
        assert_eq!(caps.bucket_m_shapes, vec![1, 64, 256]);
        assert!(caps.supports_zero_copy_shared_buf);
        assert!(caps.supports_async_events);

        // Admit legal static workloads
        rt.admit_workload(CoprocWorkloadKind::Embedding, 1)?;
        rt.admit_workload(CoprocWorkloadKind::Reranker, 64)?;
        rt.admit_workload(CoprocWorkloadKind::VisionEncoder, 256)?;
        rt.admit_workload(CoprocWorkloadKind::DraftHead, 1)?;
        rt.admit_workload(CoprocWorkloadKind::DensePrefillBucket, 64)?;

        // Reject unsupported bucket
        assert!(matches!(
            rt.admit_workload(CoprocWorkloadKind::DensePrefillBucket, 128),
            Err(CoprocError::UnsupportedBucketShape {
                backend: CoprocBackend::AppleAne,
                bucket_m: 128,
                ..
            })
        ));

        // Reject dynamic MoE routing per D2
        let moe_compile = rt.compile_static_bucket(
            &CoprocCompileSpec {
                workload: CoprocWorkloadKind::DensePrefillBucket,
                bucket_m: 64,
                hidden_size: 256,
                intermediate_size: 512,
                quant_bits: 8,
                has_dynamic_moe_routing: true,
                cache_dir: None,
            },
            &[1, 2, 3, 4],
        );
        assert!(matches!(
            moe_compile,
            Err(CoprocError::DynamicMoeRoutingForbidden { .. })
        ));

        let graph = rt.compile_static_bucket(
            &CoprocCompileSpec {
                workload: CoprocWorkloadKind::DensePrefillBucket,
                bucket_m: 64,
                hidden_size: 256,
                intermediate_size: 512,
                quant_bits: 8,
                has_dynamic_moe_routing: false,
                cache_dir: None,
            },
            &[10, 20, 30, 40],
        )?;
        let input = [7_u8, 8, 9, 10];
        let mut output = [0_u8; 4];
        let ev = rt.submit_async(&graph, &input, &mut output, 0)?;
        rt.await_event(ev, 1_000_000)?;
        assert_eq!(output, input);
        drop(graph);
        assert_eq!(
            MOCK_DESTROY_COUNT.load(Ordering::Relaxed),
            before_destroys + 1
        );

        // ABI 210 shared buffer registration & RAII Drop unregister (survives CoprocRuntime drop)
        assert!(rt.supports_shared_buffer_registration());
        let reg_before = MOCK_SHARED_REG_COUNT.load(Ordering::Relaxed);
        let unreg_before = MOCK_SHARED_UNREG_COUNT.load(Ordering::Relaxed);
        let host_payload = [1_u8, 2, 3, 4, 5, 6, 7, 8];
        let shared = rt.register_shared_buffer(&host_payload)?;
        drop(rt);
        assert_eq!(shared.handle(), 555);
        assert_eq!(shared.byte_len(), 8);
        assert_eq!(MOCK_SHARED_REG_COUNT.load(Ordering::Relaxed), reg_before + 1);
        drop(shared);
        assert_eq!(
            MOCK_SHARED_UNREG_COUNT.load(Ordering::Relaxed),
            unreg_before + 1
        );
        Ok(())
    }
}
