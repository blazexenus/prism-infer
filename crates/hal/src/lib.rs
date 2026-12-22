//! L5 Hardware Abstraction Layer for `prism-infer`.
//!
//! This crate is the **sole** crate in the `prism-infer` workspace permitted to contain `unsafe` FFI
//! calls (`HalBackendVTable`, `dlopen` GPU plugins, and POSIX SHM). All public APIs exposed
//! to `prism-infer` are 100% safe Rust.

pub mod coproc;
mod cuda_probe;
pub mod decode_floor;
pub mod encoder_graph;
pub mod exec_plan;
mod ffi;
pub mod ggml_quant;
pub mod memory_pressure;
pub mod metal_graph;
pub mod mmap;
pub mod probe;
mod resident_quant;
pub mod shm;
pub mod storage_io;
pub mod topology;
pub mod vulkan;

pub use coproc::{
    ALL_COPROC_BACKENDS, CoprocCaps, CoprocCompileSpec, CoprocCompiledGraph, CoprocError,
    CoprocRuntime, CoprocSharedBuffer, CoprocWorkloadKind, CoprocWorkloadRequest,
    PRISM_COPROC_ABI_VERSION, PRISM_COPROC_ABI_VERSION_200,
};
pub use encoder_graph::{
    EncoderArchKind, EncoderGraphConfig, EncoderLayerRef, EncoderPoolMode, GpuEncoderGraph,
};
pub use decode_floor::{DECODE_FLOOR_GATE_PCT, DecodeFloorLedger, KernelFloorEntry};
pub use exec_plan::{
    CompiledExecPlan, HAL_EXEC_FLAG_APPLY_SOFTMAX, HAL_EXEC_FLAG_SHADOW_ROLLBACK,
    HAL_EXEC_FLAG_UNIT_OFFSET, HAL_EXEC_FLAG_USE_GELU, HAL_EXEC_FLAG_VENDOR_GEMM,
    HAL_EXEC_FLAG_ZERO_COPY_MMAP, HalCommGroup, HalExecOpDesc, HalExecOpKind, HalExecPlanDesc,
    HalExecStepArgs,
};
pub use ffi::{
    CudaDriverPluginPlan, CudaSlotFilenames, PRISM_HAL_ABI_VERSION, cuda_plugin_plan_for_driver,
    cuda_plugin_plan_for_driver_os, cuda_slot_filenames_for_os, format_cuda_driver_version,
    probe_cublaslt_library, probe_nvidia_cuda_driver_version,
};
pub use probe::{
    BackendAvailabilityStatus, LocalBackendAvailability, LocalHardwareProbeReport,
    probe_local_hardware_availability,
};
pub use ggml_quant::{GgmlQuantKind, dequant_ggml_row, gemm_ggml_cpu_simd, gemm_ggml_raw, gemv_ggml_raw};
pub use metal_graph::supports_ggml_embed_type;
pub use memory_pressure::{
    OsMemoryPressureLevel, OsMemoryPressureMonitor, OsMemoryPressureSnapshot,
    probe_os_memory_pressure,
};
pub use mmap::{
    FileLockGuard, ReadOnlyMmap, is_rotational_disk, is_rotational_sysfs_flag,
    is_virtual_block_device,
};
pub use storage_io::{
    AlignedIoBuffer, AsyncStorageEngine, DecodeFloorReport, DirectIoFile, DirectReadBatchItem,
    DirectReadOutcome, IoLease, IoPriority, PRISM_STORAGE_ABI_VERSION, PRISM_STORAGE_ALIGN_BYTES,
    PrioritizedDirectReadItem, PrioritizedReadError, ScheduledIoTicket, StorageIoStats,
    StorageProbeInfo, StorageTierKind, VolumeDispatchOutcome, VolumeIoScheduler, VolumeKey,
    measure_host_bandwidth_floor_gbps,
};
pub use topology::{
    DeviceTopologyInfo, HalMemoryDomainKind, HalTopologyProbeHint, MemoryDomain,
    topology_from_device_info, topology_from_device_info_with_slot, topology_from_hal_probe,
};
pub use vulkan::{
    PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS, SpirvModuleHeaderInfo, VulkanBackendCaps,
    VulkanCapabilityProbe, probe_vulkan_plugin_caps, validate_embedded_spirv_modules,
};

unsafe extern "C" {
    fn prism_hal_cpu_gemv_ggml_simd(
        ggml_type: u32,
        out_dim: usize,
        in_dim: usize,
        x: *const f32,
        raw_w: *const u8,
        y: *mut f32,
    ) -> std::ffi::c_int;
    fn prism_hal_cpu_simd_arch() -> *const std::ffi::c_char;
    fn prism_hal_cpu_dot_i8_simd(
        n: usize,
        a: *const i8,
        b: *const i8,
        out_dot: *mut i32,
    ) -> std::ffi::c_int;
    fn prism_hal_cpu_alloc_numa_first_touch(bytes: usize, numa_node: u32) -> *mut c_void;
    fn prism_hal_cpu_free_numa(ptr: *mut c_void, bytes: usize);
    fn prism_hal_cpu_bind_thread_numa(numa_node: u32, worker_idx: u32) -> std::ffi::c_int;
}

/// Binds the calling worker thread to the specified NUMA node (and logical worker index).
/// Returns `true` when the OS scheduler affinity/QoS hint succeeded.
#[must_use]
pub fn bind_current_thread_numa(numa_node: u32, worker_idx: u32) -> bool {
    unsafe { prism_hal_cpu_bind_thread_numa(numa_node, worker_idx) == 0 }
}

/// 16 KiB / 64 B aligned VM buffer pre-faulted with parallel NUMA first-touch semantics
/// so host-resident expert weights map onto local NUMA DRAM pages for CPU SIMD decode.
#[derive(Debug)]
pub struct NumaFirstTouchBuffer {
    ptr: std::ptr::NonNull<u8>,
    bytes: usize,
    numa_node: u32,
}

// SAFETY: Owns an independent OS VM allocation whose bytes obey normal Rust aliasing rules.
unsafe impl Send for NumaFirstTouchBuffer {}
unsafe impl Sync for NumaFirstTouchBuffer {}

impl NumaFirstTouchBuffer {
    /// Allocates and parallel first-touch faults `bytes` pages targeting `numa_node`.
    pub fn new(bytes: usize, numa_node: u32) -> Result<Self, HalError> {
        if bytes == 0 {
            return Err(HalError::InvalidArgument(
                "NumaFirstTouchBuffer requires non-zero bytes".to_owned(),
            ));
        }
        let raw = unsafe { prism_hal_cpu_alloc_numa_first_touch(bytes, numa_node) };
        let Some(nn) = std::ptr::NonNull::new(raw.cast::<u8>()) else {
            return Err(HalError::KernelFailed(format!(
                "prism_hal_cpu_alloc_numa_first_touch({bytes}, {numa_node}) returned null"
            )));
        };
        Ok(Self {
            ptr: nn,
            bytes,
            numa_node,
        })
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.bytes
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    #[must_use]
    pub const fn numa_node(&self) -> u32 {
        self.numa_node
    }

    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.bytes) }
    }
}

impl Drop for NumaFirstTouchBuffer {
    fn drop(&mut self) {
        unsafe {
            prism_hal_cpu_free_numa(self.ptr.as_ptr().cast::<c_void>(), self.bytes);
        }
    }
}

/// Returns the compile-time selected C11 SIMD architecture tag (e.g. `aarch64_neon_dotprod`).
#[must_use]
pub fn cpu_simd_arch_tag() -> &'static str {
    let ptr = unsafe { prism_hal_cpu_simd_arch() };
    if ptr.is_null() {
        return "scalar";
    }
    unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_str()
        .unwrap_or("scalar")
}

/// Computes an `i8` dot product via C11 SIMD (`AVX-512 VNNI` / `ARM dotprod` / scalar fallback).
pub fn dot_i8_cpu_simd(a: &[i8], b: &[i8]) -> Result<i32, HalError> {
    if a.is_empty() || a.len() != b.len() {
        return Err(HalError::InvalidArgument(
            "dot_i8_cpu_simd requires non-empty equal-length slices".to_owned(),
        ));
    }
    let mut out: i32 = 0;
    let rc = unsafe { prism_hal_cpu_dot_i8_simd(a.len(), a.as_ptr(), b.as_ptr(), &mut out) };
    if rc != 0 {
        return Err(HalError::KernelFailed(format!(
            "prism_hal_cpu_dot_i8_simd returned {rc}"
        )));
    }
    Ok(out)
}

/// Computes `y[out_dim] = W_ggml[out_dim, in_dim] * x[in_dim]` using the C11 SIMD microkernel
/// (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `MXFP4`), transparently falling back to `gemv_ggml_raw`
/// for GGML types not implemented by the C11 SIMD microkernel.
pub fn gemv_ggml_cpu_simd(
    kind: GgmlQuantKind,
    out_dim: usize,
    in_dim: usize,
    raw_weights: &[u8],
    x: &[f32],
    y: &mut [f32],
) -> Result<(), HalError> {
    gemm_ggml_cpu_simd(kind, 1, out_dim, in_dim, raw_weights, x, y)
}

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use prism_protocol::AccelBackend;
use thiserror::Error;

use crate::ffi::{
    HAL_STATE_GQA_PAGED, HAL_STATE_LINEAR_RECUR, HAL_STATE_MLA_LATENT, HAL_STATE_SWA_RING,
    HAL_VERIFY_MASK_CAUSAL, HAL_VERIFY_MASK_NONE, HAL_VERIFY_MASK_TREE, HalDeviceHealthRaw,
    LoadedHalVTable, PrismHalDeviceInfoRaw, decode_backend_kind,
    decode_c_str, prism_hal_query_device_health, prism_hal_verify_tree_mask_support,
};

#[derive(Debug, Error)]
pub enum HalError {
    #[error("invalid HAL argument: {0}")]
    InvalidArgument(String),
    #[error("HAL backend kernel failed: {0}")]
    KernelFailed(String),
    #[error("HAL backend unavailable: {0}")]
    Unavailable(String),
    #[error("SHM error: {0}")]
    Shm(String),
}

/// Unified State Pool physical layout kind (`HAL_ABI_VERSION = 210`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HalStateKind {
    #[default]
    GqaPaged = HAL_STATE_GQA_PAGED,
    SwaRing = HAL_STATE_SWA_RING,
    LinearRecur = HAL_STATE_LINEAR_RECUR,
    MlaLatent = HAL_STATE_MLA_LATENT,
}

impl HalStateKind {
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            HAL_STATE_GQA_PAGED => Some(Self::GqaPaged),
            HAL_STATE_SWA_RING => Some(Self::SwaRing),
            HAL_STATE_LINEAR_RECUR => Some(Self::LinearRecur),
            HAL_STATE_MLA_LATENT => Some(Self::MlaLatent),
            _ => None,
        }
    }
}

impl TryFrom<u32> for HalStateKind {
    type Error = HalError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::from_raw(value)
            .ok_or_else(|| HalError::InvalidArgument(format!("unknown HalStateKind value: {value}")))
    }
}

/// Speculative decoding attention verification mask mode (`HAL_ABI_VERSION = 210`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HalVerifyMaskMode {
    #[default]
    None = HAL_VERIFY_MASK_NONE,
    Causal = HAL_VERIFY_MASK_CAUSAL,
    TreeMask = HAL_VERIFY_MASK_TREE,
}

impl HalVerifyMaskMode {
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            HAL_VERIFY_MASK_NONE => Some(Self::None),
            HAL_VERIFY_MASK_CAUSAL => Some(Self::Causal),
            HAL_VERIFY_MASK_TREE => Some(Self::TreeMask),
            _ => None,
        }
    }
}

impl TryFrom<u32> for HalVerifyMaskMode {
    type Error = HalError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::from_raw(value).ok_or_else(|| {
            HalError::InvalidArgument(format!("unknown HalVerifyMaskMode value: {value}"))
        })
    }
}

/// 3D M-RoPE position coordinate buffer (`[3, total_tokens]` planar: temporal, height, width).
///
/// Supports both pure-text sequences (`t == h == w`) and multimodal M-RoPE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HalPosition3D {
    position_ids_3d: Vec<i32>,
    total_tokens: usize,
    is_multimodal: bool,
}

impl HalPosition3D {
    /// Builds pure-text 3D coordinates where temporal, height, and width share `positions`.
    pub fn from_text(positions: &[i32]) -> Result<Self, HalError> {
        let total_tokens = positions.len();
        if total_tokens > i32::MAX as usize {
            return Err(HalError::InvalidArgument(
                "HalPosition3D total_tokens exceeds i32::MAX".to_owned(),
            ));
        }
        let mut position_ids_3d = Vec::with_capacity(total_tokens.saturating_mul(3));
        position_ids_3d.extend_from_slice(positions);
        position_ids_3d.extend_from_slice(positions);
        position_ids_3d.extend_from_slice(positions);
        Ok(Self {
            position_ids_3d,
            total_tokens,
            is_multimodal: false,
        })
    }

    /// Builds multimodal 3D M-RoPE coordinates from equal-length temporal, height, and width axes.
    pub fn from_3d(temporal: &[i32], height: &[i32], width: &[i32]) -> Result<Self, HalError> {
        if temporal.len() != height.len() || temporal.len() != width.len() {
            return Err(HalError::InvalidArgument(format!(
                "HalPosition3D axis length mismatch: t={}, h={}, w={}",
                temporal.len(),
                height.len(),
                width.len()
            )));
        }
        let total_tokens = temporal.len();
        if total_tokens > i32::MAX as usize {
            return Err(HalError::InvalidArgument(
                "HalPosition3D total_tokens exceeds i32::MAX".to_owned(),
            ));
        }
        let is_multimodal = temporal != height || temporal != width;
        let mut position_ids_3d = Vec::with_capacity(total_tokens.saturating_mul(3));
        position_ids_3d.extend_from_slice(temporal);
        position_ids_3d.extend_from_slice(height);
        position_ids_3d.extend_from_slice(width);
        Ok(Self {
            position_ids_3d,
            total_tokens,
            is_multimodal,
        })
    }

    /// Wraps a pre-flattened `[3, total_tokens]` planar coordinate buffer after validating its shape.
    pub fn from_planar(
        position_ids_3d: Vec<i32>,
        total_tokens: usize,
        is_multimodal: bool,
    ) -> Result<Self, HalError> {
        if total_tokens > i32::MAX as usize {
            return Err(HalError::InvalidArgument(
                "HalPosition3D total_tokens exceeds i32::MAX".to_owned(),
            ));
        }
        let expected_len = total_tokens
            .checked_mul(3)
            .ok_or_else(|| HalError::InvalidArgument("HalPosition3D length overflow".to_owned()))?;
        if position_ids_3d.len() != expected_len {
            return Err(HalError::InvalidArgument(format!(
                "HalPosition3D planar buffer len {} != expected {}",
                position_ids_3d.len(),
                expected_len
            )));
        }
        Ok(Self {
            position_ids_3d,
            total_tokens,
            is_multimodal,
        })
    }

    pub fn position_ids_3d(&self) -> &[i32] {
        &self.position_ids_3d
    }

    pub const fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub const fn is_multimodal(&self) -> bool {
        self.is_multimodal
    }

    pub fn axis_temporal(&self) -> &[i32] {
        &self.position_ids_3d[..self.total_tokens]
    }

    pub fn axis_height(&self) -> &[i32] {
        &self.position_ids_3d[self.total_tokens..self.total_tokens * 2]
    }

    pub fn axis_width(&self) -> &[i32] {
        &self.position_ids_3d[self.total_tokens * 2..]
    }

    pub fn token_coords(&self, token_idx: usize) -> Option<[i32; 3]> {
        if token_idx >= self.total_tokens {
            return None;
        }
        Some([
            self.position_ids_3d[token_idx],
            self.position_ids_3d[self.total_tokens + token_idx],
            self.position_ids_3d[self.total_tokens * 2 + token_idx],
        ])
    }
}

/// Real-time device thermal, ECC, and memory health snapshot (`HAL_ABI_VERSION = 210`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalDeviceHealth {
    pub temp_celsius: f32,
    pub ecc_uncorrected_errors: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub throttled: bool,
    pub healthy: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HalDeviceInfo {
    pub abi_version: u32,
    pub backend: AccelBackend,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub safe_mem_budget_bytes: u64,
    pub est_bandwidth_gbps: f64,
    pub is_unified_memory: bool,
    pub weight_layout_ver: u32,
    pub supports_hw_fp8: bool,
    pub supports_hw_nvfp4: bool,
    pub supports_w4_kernel: bool,
    pub supports_metal4_tensor_ops: bool,
    pub supports_graph_capture: bool,
    pub arch_tag: String,
    pub device_name: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalCrossoverProfile {
    pub m_cross: i32,
    pub prefill_us_per_tok: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub trans_b: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct W8GemvShape {
    pub out_dim: usize,
    pub in_dim: usize,
    pub group_size: usize,
}


pub struct FusedSwiGluW8<'a> {
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub group_size: usize,
    pub wht_block_size: usize,
    pub gate_w: &'a HalResidentBuffer,
    pub gate_s: &'a HalResidentBuffer,
    pub up_w: &'a HalResidentBuffer,
    pub up_s: &'a HalResidentBuffer,
    pub down_w: &'a HalResidentBuffer,
    pub down_s: &'a HalResidentBuffer,
}

/// Element type tag stored on [`HalResidentBuffer`] to enforce Safe Rust memory/type bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HalBufferDtype {
    F32,
    I8,
    U8,
}

/// RAII handle to a persistent zero-copy device buffer (e.g. Metal UMA `MTLBuffer`).
pub struct HalResidentBuffer {
    vtable: Arc<LoadedHalVTable>,
    handle: u64,
    bytes: usize,
    dtype: HalBufferDtype,
    backend: AccelBackend,
    /// Keeps an underlying `.prism` `ReadOnlyMmap` alive when mapped via `newBufferWithBytesNoCopy:`.
    _keep_alive: Option<Arc<ReadOnlyMmap>>,
}

impl HalResidentBuffer {
    pub const fn handle(&self) -> u64 {
        self.handle
    }

    pub const fn byte_len(&self) -> usize {
        self.bytes
    }

    pub const fn dtype(&self) -> HalBufferDtype {
        self.dtype
    }

    pub const fn backend(&self) -> AccelBackend {
        self.backend
    }

    fn validate_for(
        &self,
        expected_backend: AccelBackend,
        expected_dtype: HalBufferDtype,
        required_bytes: usize,
        label: &str,
    ) -> Result<(), HalError> {
        if self.handle == 0 {
            return Err(HalError::InvalidArgument(format!(
                "{label}: null HalResidentBuffer handle"
            )));
        }
        if self.backend != expected_backend {
            return Err(HalError::InvalidArgument(format!(
                "{label}: cross-backend HalResidentBuffer ({:?} != {:?})",
                self.backend, expected_backend
            )));
        }
        if self.dtype != expected_dtype {
            return Err(HalError::InvalidArgument(format!(
                "{label}: HalResidentBuffer dtype mismatch ({:?} != {:?})",
                self.dtype, expected_dtype
            )));
        }
        if self.bytes < required_bytes {
            return Err(HalError::InvalidArgument(format!(
                "{label}: HalResidentBuffer byte length {} < required {required_bytes}",
                self.bytes
            )));
        }
        Ok(())
    }
}

impl std::fmt::Debug for HalResidentBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HalResidentBuffer")
            .field("handle", &self.handle)
            .field("bytes", &self.bytes)
            .field("dtype", &self.dtype)
            .field("backend", &self.backend)
            .finish()
    }
}

impl Drop for HalResidentBuffer {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(vt) = self.vtable.vtable()
            && let Some(unreg) = vt.unregister_buffer
        {
            unsafe { unreg(self.handle) };
        }
    }
}

/// Safe handle to an active L5 hardware compute backend.
#[derive(Clone)]
pub struct HalDevice {
    vtable: Arc<LoadedHalVTable>,
    info: HalDeviceInfo,
    topo_hint: HalTopologyProbeHint,
}

impl std::fmt::Debug for HalDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HalDevice")
            .field("info", &self.info)
            .field("topo_hint", &self.topo_hint)
            .finish()
    }
}

impl HalDevice {
    /// Initializes the requested backend (with optional `dlopen` plugin directory),
    /// falling back gracefully to CPU/Accelerate on `AccelBackend::Auto`.
    pub fn initialize(
        preferred: AccelBackend,
        plugin_dir: Option<&Path>,
    ) -> Result<Self, HalError> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let effective_dir = plugin_dir.or(exe_dir.as_deref());
        let loaded = match preferred {
            AccelBackend::Auto => {
                if let Some(metal) = LoadedHalVTable::metal() {
                    metal
                } else if let Some(dir) = effective_dir {
                    [
                        AccelBackend::Cuda,
                        AccelBackend::Rocm,
                        AccelBackend::Cann,
                        AccelBackend::Vulkan,
                    ]
                    .into_iter()
                    .find_map(|backend| {
                        let candidate = LoadedHalVTable::load_plugin(dir, backend)?;
                        probe_vtable(&candidate).is_ok().then_some(candidate)
                    })
                    .unwrap_or_else(LoadedHalVTable::cpu)
                } else {
                    LoadedHalVTable::cpu()
                }
            }
            AccelBackend::Metal => LoadedHalVTable::metal()
                .ok_or_else(|| HalError::Unavailable("Metal backend unavailable on host".to_owned()))?,
            AccelBackend::Cuda
            | AccelBackend::Rocm
            | AccelBackend::Cann
            | AccelBackend::Vulkan => {
                let dir = effective_dir.ok_or_else(|| {
                    HalError::Unavailable(format!("no hal_plugin_dir configured for {preferred:?}"))
                })?;
                LoadedHalVTable::load_plugin_checked(dir, preferred)
                    .map_err(HalError::Unavailable)?
            }
            AccelBackend::Cpu => LoadedHalVTable::cpu(),
        };

        let (info, topo_hint) = probe_vtable(&loaded)?;
        tracing::info!(
            backend = ?info.backend,
            device = %info.device_name,
            total_gb = info.total_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            bw_gbps = info.est_bandwidth_gbps,
            unified = info.is_unified_memory,
            abi = info.abi_version,
            "prism-infer L5 HAL initialized"
        );
        Ok(Self {
            vtable: Arc::new(loaded),
            info,
            topo_hint,
        })
    }

    pub fn info(&self) -> &HalDeviceInfo {
        &self.info
    }

    /// Scans `plugin_dir` for dynamically loadable GPU HAL plugin files (`cuda`, `rocm`, `cann`, `vulkan`)
    /// matching the target OS naming convention, without falsely claiming hardware usability before `dlopen` + probe.
    #[must_use]
    pub fn discover_plugin_backends(plugin_dir: &Path) -> Vec<(AccelBackend, std::path::PathBuf)> {
        LoadedHalVTable::discover_plugin_files(plugin_dir)
    }

    /// Derives deterministic physical topology and `MemoryDomain` metadata for arbitration,
    /// prioritizing HAL-reported `device_uuid`, `memory_domain_kind`, and `numa_node_id`.
    #[must_use]
    pub fn topology_info(&self) -> DeviceTopologyInfo {
        topology::topology_from_hal_probe(&self.info, 0, self.topo_hint)
    }

    /// Returns the 16-byte physical device UUID reported by the ABI 210 HAL probe (or derived fallback).
    #[must_use]
    pub fn device_uuid(&self) -> [u8; 16] {
        self.topology_info().device_uuid
    }

    /// Returns the ABI 210 hardware memory domain classification reported by the backend.
    #[must_use]
    pub fn memory_domain_kind(&self) -> HalMemoryDomainKind {
        self.topo_hint.memory_domain_kind.unwrap_or_else(|| {
            if self.info.backend == AccelBackend::Cpu {
                HalMemoryDomainKind::HostRam
            } else if self.info.is_unified_memory {
                HalMemoryDomainKind::UnifiedUma
            } else {
                HalMemoryDomainKind::DedicatedVram
            }
        })
    }

    /// Returns the NUMA node index reported by the ABI 210 HAL probe.
    #[must_use]
    pub const fn numa_node_id(&self) -> u32 {
        self.topo_hint.numa_node_id
    }

    /// Compiles a flat ABI 210 [`HalExecPlanDesc`] on this device.
    pub fn compile_exec_plan(&self, desc: &HalExecPlanDesc) -> Result<CompiledExecPlan, HalError> {
        CompiledExecPlan::compile(self, desc)
    }

    /// Generates a unique 16-byte collective group UID for multi-GPU tensor parallelism.
    pub fn generate_comm_uid(&self) -> Result<[u8; 16], HalError> {
        HalCommGroup::generate_uid(self)
    }

    /// Initializes a tensor-parallel collective communicator rank on this device.
    pub fn init_comm_rank(
        &self,
        nranks: i32,
        uid: [u8; 16],
        rank: i32,
        dev_id: i32,
    ) -> Result<HalCommGroup, HalError> {
        HalCommGroup::init_rank(self, nranks, uid, rank, dev_id)
    }

    pub(crate) fn loaded_vtable(&self) -> &Arc<LoadedHalVTable> {
        &self.vtable
    }

    /// Overrides the host-pinned MoE allocation budget (bytes) when running on CUDA plugins
    /// exporting `prism_cuda_set_moe_pinned_budget_bytes`. No-op on Metal UMA / CPU backends.
    pub fn set_moe_pinned_budget_bytes(&self, bytes: u64) {
        if let Some(f) = self.vtable.set_moe_pinned_budget_fn {
            unsafe { f(bytes) };
        }
    }

    /// Measures true hardware streaming decode bandwidth floor (GB/s) with cache eviction.
    ///
    /// On CUDA plugins exporting `prism_cuda_measure_decode_floor_gbps`, sweeps a rotating
    /// `max(4 * l2CacheSize, 256 MiB)` VRAM buffer. On macOS Metal, sweeps a rotating
    /// `>= 128 MiB` (clamped by `recommendedMaxWorkingSetSize / 16`, minimum `64 MiB`) shared
    /// UMA buffer on the GPU to evict SLC/L2 caches, falling back to
    /// [`measure_host_bandwidth_floor_gbps`] when Metal is unavailable. On CPU backends, sweeps
    /// the host RAM cache-evicting buffer via [`measure_host_bandwidth_floor_gbps`].
    pub fn measure_decode_floor_gbps(&self) -> Result<f64, HalError> {
        if let Some(f) = self.vtable.measure_decode_floor_gbps_fn {
            let mut gbps = 0.0_f64;
            let rc = unsafe { f(&mut gbps) };
            if rc != 0 {
                return Err(HalError::KernelFailed(format!(
                    "prism_cuda_measure_decode_floor_gbps returned {rc}"
                )));
            }
            if !gbps.is_finite() || gbps <= 0.0 {
                return Err(HalError::KernelFailed(format!(
                    "invalid CUDA decode floor bandwidth: {gbps}"
                )));
            }
            return Ok(gbps);
        }
        if self.info.backend == AccelBackend::Cuda {
            return Err(HalError::Unavailable(
                "prism_cuda_measure_decode_floor_gbps symbol not exported by CUDA plugin".to_owned(),
            ));
        }
        #[cfg(target_os = "macos")]
        if self.info.backend == AccelBackend::Metal {
            let mut gbps = 0.0_f64;
            let rc = unsafe { crate::ffi::prism_metal_measure_decode_floor_gbps(&mut gbps) };
            if rc == 0 && gbps.is_finite() && gbps > 0.0 {
                return Ok(gbps);
            }
            tracing::debug!(
                rc,
                gbps,
                "prism_metal_measure_decode_floor_gbps unavailable; falling back to host floor"
            );
        }
        let gbps = measure_host_bandwidth_floor_gbps(64 * 1024 * 1024);
        if !gbps.is_finite() || gbps <= 0.0 {
            return Err(HalError::KernelFailed(format!(
                "host bandwidth floor measurement failed: {gbps}"
            )));
        }
        Ok(gbps)
    }

    /// Runs CPU-side C11 SIMD GGML block-quantized GEMV (with transparent scalar fallback).
    pub fn gemv_ggml_cpu_simd(
        &self,
        kind: GgmlQuantKind,
        out_dim: usize,
        in_dim: usize,
        raw_weights: &[u8],
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), HalError> {
        gemv_ggml_cpu_simd(kind, out_dim, in_dim, raw_weights, x, y)
    }

    pub(crate) fn graph_vtable_handle(
        &self,
    ) -> Option<(Arc<LoadedHalVTable>, *const std::ffi::c_void)> {
        self.vtable
            .graph_vtable_ptr
            .map(|p| (Arc::clone(&self.vtable), p))
    }

    pub(crate) fn encoder_graph_vtable(
        &self,
    ) -> Option<(Arc<LoadedHalVTable>, *const crate::ffi::PrismEncoderGraphVTableRaw)> {
        self.vtable
            .encoder_graph_vtable_ptr
            .map(|p| (Arc::clone(&self.vtable), p))
    }

    /// Returns `true` when the active HAL backend supports the GPU-resident bidirectional encoder graph.
    #[must_use]
    pub fn supports_encoder_graph(&self) -> bool {
        self.vtable.encoder_graph_vtable_ptr.is_some()
    }

    pub fn backend(&self) -> AccelBackend {
        self.info.backend
    }

    /// Queries real-time device thermal, ECC, and memory health for the primary device (`dev_id = 0`).
    pub fn query_device_health(&self) -> Result<HalDeviceHealth, HalError> {
        self.query_device_health_for(0)
    }

    /// Queries real-time device thermal, ECC, and memory health for a specific device index.
    pub fn query_device_health_for(&self, dev_id: i32) -> Result<HalDeviceHealth, HalError> {
        if dev_id < 0 {
            return Err(HalError::InvalidArgument(format!(
                "query_device_health dev_id must be >= 0, got {dev_id}"
            )));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        if vt.query_device_health.is_none() {
            return Err(HalError::Unavailable(
                "query_device_health not implemented by HAL backend".to_owned(),
            ));
        }
        let mut raw = HalDeviceHealthRaw::default();
        let rc = unsafe { prism_hal_query_device_health(self.vtable.ptr, dev_id, &mut raw) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "query_device_health returned {rc}"
            )));
        }
        Ok(HalDeviceHealth {
            temp_celsius: raw.temp_celsius,
            ecc_uncorrected_errors: raw.ecc_uncorrected_errors,
            vram_used_bytes: raw.vram_used_bytes,
            vram_total_bytes: raw.vram_total_bytes,
            throttled: raw.throttled != 0,
            healthy: raw.healthy != 0 && raw.ecc_uncorrected_errors == 0,
        })
    }

    /// Queries whether the active HAL backend supports the requested speculative verification mask mode.
    pub fn verify_tree_mask_support(&self, mode: HalVerifyMaskMode) -> bool {
        if self.vtable.vtable().is_none() {
            return false;
        }
        unsafe { prism_hal_verify_tree_mask_support(self.vtable.ptr, mode.as_raw()) > 0 }
    }

    /// Returns `true` if the active GPU graph backend supports O(1) multi-slot KV switching (`select_kv_slot` / `reset_kv_slot`).
    #[must_use]
    pub fn supports_multi_slot_kv_graph(&self) -> bool {
        if let Some((lib, _)) = self.graph_vtable_handle() {
            return lib.graph_select_kv_slot_fn.is_some() && lib.graph_reset_kv_slot_fn.is_some();
        }
        cfg!(target_os = "macos") && self.backend() == AccelBackend::Metal
    }

    /// Returns `true` if the active GPU graph backend supports multi-slot batched decode (`forward_batch_tokens`).
    #[must_use]
    pub fn supports_batched_decode(&self) -> bool {
        if let Some((lib, _)) = self.graph_vtable_handle() {
            return lib.graph_forward_batch_tokens_fn.is_some();
        }
        cfg!(target_os = "macos") && self.backend() == AccelBackend::Metal
    }

    /// Returns `true` if the active GPU graph backend supports direct GGML embedding table lookup
    /// (`attach_embed_ggml`), allowing callers to skip CPU F32 embedding dequantization and `embed_f16`.
    #[must_use]
    pub fn supports_ggml_embed_lookup(&self) -> bool {
        if let Some((lib, _)) = self.graph_vtable_handle() {
            return lib.graph_attach_embed_ggml_fn.is_some();
        }
        cfg!(target_os = "macos") && self.backend() == AccelBackend::Metal
    }

    /// Registers a persistent device-resident `f32` weight buffer (returns `None` on CPU-only backends).
    pub fn register_f32_buffer(&self, data: &[f32]) -> Option<HalResidentBuffer> {
        if data.is_empty() {
            return None;
        }
        let vt = self.vtable.vtable()?;
        let reg = vt.register_buffer?;
        let bytes = std::mem::size_of_val(data);
        let handle = unsafe { reg(data.as_ptr().cast::<c_void>(), bytes) };
        if handle == 0 {
            None
        } else {
            Some(HalResidentBuffer {
                vtable: Arc::clone(&self.vtable),
                handle,
                bytes,
                dtype: HalBufferDtype::F32,
                backend: self.info.backend,
                _keep_alive: None,
            })
        }
    }

    /// Registers a persistent device-resident `i8` quantized weight buffer.
    pub fn register_i8_buffer(&self, data: &[i8]) -> Option<HalResidentBuffer> {
        if data.is_empty() {
            return None;
        }
        let vt = self.vtable.vtable()?;
        let reg = vt.register_buffer?;
        let bytes = data.len();
        let handle = unsafe { reg(data.as_ptr().cast::<c_void>(), bytes) };
        if handle == 0 {
            None
        } else {
            Some(HalResidentBuffer {
                vtable: Arc::clone(&self.vtable),
                handle,
                bytes,
                dtype: HalBufferDtype::I8,
                backend: self.info.backend,
                _keep_alive: None,
            })
        }
    }

    /// Registers a persistent device-resident `u8` packed W4 weight buffer.
    pub fn register_u8_buffer(&self, data: &[u8]) -> Option<HalResidentBuffer> {
        if data.is_empty() {
            return None;
        }
        let vt = self.vtable.vtable()?;
        let reg = vt.register_buffer?;
        let bytes = data.len();
        let handle = unsafe { reg(data.as_ptr().cast::<c_void>(), bytes) };
        if handle == 0 {
            None
        } else {
            Some(HalResidentBuffer {
                vtable: Arc::clone(&self.vtable),
                handle,
                bytes,
                dtype: HalBufferDtype::U8,
                backend: self.info.backend,
                _keep_alive: None,
            })
        }
    }

    /// Maps a `16KB`-page-aligned `[offset .. offset + logical_bytes)` slice inside a `.prism`
    /// `ReadOnlyMmap` directly into Apple Silicon UMA (`newBufferWithBytesNoCopy:`) with zero copy,
    /// falling back transparently to `register_buffer` on discrete GPUs or non-aligned slices.
    pub fn register_mmap_slice(
        &self,
        mmap: &Arc<ReadOnlyMmap>,
        offset: usize,
        logical_bytes: usize,
        dtype: HalBufferDtype,
    ) -> Option<HalResidentBuffer> {
        if logical_bytes == 0 {
            return None;
        }
        if dtype == HalBufferDtype::F32 && !logical_bytes.is_multiple_of(4) {
            return None;
        }
        let slice_end = offset.checked_add(logical_bytes)?;
        let full = mmap.as_slice();
        if slice_end > full.len() {
            return None;
        }
        #[cfg(target_os = "macos")]
        {
            const PAGE_16K: usize = 16_384;
            let ptr = unsafe { full.as_ptr().add(offset) };
            let aligned_bytes = logical_bytes.next_multiple_of(PAGE_16K);
            if self.info.backend == AccelBackend::Metal
                && (ptr as usize).is_multiple_of(PAGE_16K)
                && offset
                    .checked_add(aligned_bytes)
                    .is_some_and(|end| end <= full.len())
            {
                let handle = unsafe {
                    crate::ffi::prism_hal_metal_register_nocopy(ptr.cast::<c_void>(), aligned_bytes)
                };
                if handle != 0 {
                    return Some(HalResidentBuffer {
                        vtable: Arc::clone(&self.vtable),
                        handle,
                        bytes: logical_bytes,
                        dtype,
                        backend: self.info.backend,
                        _keep_alive: Some(Arc::clone(mmap)),
                    });
                }
            }
        }
        let vt = self.vtable.vtable()?;
        let reg = vt.register_buffer?;
        let handle = unsafe {
            reg(
                full.as_ptr().add(offset).cast::<c_void>(),
                logical_bytes,
            )
        };
        if handle == 0 {
            None
        } else {
            Some(HalResidentBuffer {
                vtable: Arc::clone(&self.vtable),
                handle,
                bytes: logical_bytes,
                dtype,
                backend: self.info.backend,
                _keep_alive: None,
            })
        }
    }

    /// Returns `true` when the active GPU HAL backend supports native device-resident GGML GEMV.
    #[must_use]
    pub fn supports_ggml_resident(&self) -> bool {
        self.vtable.gemv_ggml_resident_fn.is_some()
    }

    /// Native device-resident GGML block-quantized GEMV (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `F16`, `BF16`).
    pub fn gemv_ggml_resident(
        &self,
        kind: GgmlQuantKind,
        out_dim: usize,
        in_dim: usize,
        x: &[f32],
        w_buf: &HalResidentBuffer,
        y: &mut [f32],
    ) -> Result<(), HalError> {
        let expected_bytes = out_dim
            .checked_mul(kind.row_bytes(in_dim)?)
            .ok_or_else(|| HalError::InvalidArgument("gemv_ggml_resident byte overflow".to_owned()))?;
        if out_dim == 0
            || in_dim == 0
            || x.len() < in_dim
            || y.len() < out_dim
            || w_buf.bytes < expected_bytes
        {
            return Err(HalError::InvalidArgument(
                "gemv_ggml_resident buffer length mismatch".to_owned(),
            ));
        }
        let f = self.vtable.gemv_ggml_resident_fn.ok_or_else(|| {
            HalError::Unavailable("gemv_ggml_resident not implemented by active HAL".to_owned())
        })?;
        let rc = unsafe {
            f(
                kind.as_abi_u32(),
                out_dim,
                in_dim,
                x.as_ptr(),
                w_buf.handle,
                y.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "gemv_ggml_resident returned {rc}"
            )));
        }
        Ok(())
    }


    /// Runs the startup Auto-Profiler crossover micro-benchmark (`M_cross` & prefill us/tok).
    pub fn profile_gemm_crossover(&self) -> HalCrossoverProfile {
        let mut m_cross: i32 = 32;
        let mut prefill_us: f64 = 20.0;
        if let Some(vt) = self.vtable.vtable()
            && let Some(f) = vt.profile_gemm_crossover
        {
            let _ = unsafe { f(&mut m_cross, &mut prefill_us) };
        }
        HalCrossoverProfile {
            m_cross,
            prefill_us_per_tok: prefill_us,
        }
    }

    /// Fused W4A32 group-quantized GEMV (2 signed int4 nibbles per byte, bias +8).
    pub fn gemv_w4a32(
        &self,
        shape: W8GemvShape,
        x: &[f32],
        w_q4_packed: &[u8],
        scales: &[f32],
        y: &mut [f32],
    ) -> Result<(), HalError> {
        let W8GemvShape {
            out_dim,
            in_dim,
            group_size,
        } = shape;
        if group_size == 0 || in_dim == 0 || out_dim == 0 {
            return Err(HalError::InvalidArgument(
                "gemv_w4a32 dimensions must be non-zero".to_owned(),
            ));
        }
        let packed_row_bytes = in_dim.div_ceil(2);
        let groups_per_row = in_dim.div_ceil(group_size);
        if x.len() < in_dim
            || w_q4_packed.len() < out_dim.saturating_mul(packed_row_bytes)
            || scales.len() < out_dim.saturating_mul(groups_per_row)
            || y.len() < out_dim
        {
            return Err(HalError::InvalidArgument(
                "gemv_w4a32 buffer length mismatch".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .gemv_w4a32
            .ok_or_else(|| HalError::Unavailable("gemv_w4a32 not implemented".to_owned()))?;
        let rc = unsafe {
            f(
                out_dim,
                in_dim,
                group_size,
                x.as_ptr(),
                w_q4_packed.as_ptr(),
                scales.as_ptr(),
                y.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!("gemv_w4a32 returned {rc}")));
        }
        Ok(())
    }

    /// Resident zero-copy W4A32 GEMV on GPU/Metal simdgroup kernel.
    pub fn gemv_w4a32_resident(
        &self,
        shape: W8GemvShape,
        x: &[f32],
        weights_q4: &HalResidentBuffer,
        scales: &HalResidentBuffer,
        y: &mut [f32],
    ) -> Result<(), HalError> {
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let kernel = vt.gemv_w4a32_resident.ok_or_else(|| {
            HalError::Unavailable("gemv_w4a32_resident not implemented".to_owned())
        })?;
        self.gemv_resident_quant(
            resident_quant::ResidentGemvSpec {
                kernel,
                label: "gemv_w4a32_resident",
                shape,
                weight_dtype: HalBufferDtype::U8,
                packed_nibbles: true,
            },
            x,
            weights_q4,
            scales,
            y,
        )
    }

    /// Applies precomputed cos/sin RoPE (or NoPE when `cos_sin` is `None`) with optional fused QK-Norm.
    pub fn rope_cached_f32(
        &self,
        num_heads: usize,
        head_dim: usize,
        cos_sin: Option<(&[f32], &[f32])>,
        qk_norm: Option<(&[f32], f32, bool)>,
        qk: &mut [f32],
    ) -> Result<(), HalError> {
        let half = head_dim / 2;
        if num_heads == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(2)
            || qk.len() < num_heads.saturating_mul(head_dim)
            || cos_sin.is_some_and(|(c, s)| c.len() < half || s.len() < half)
            || qk_norm.is_some_and(|(g, _, _)| g.len() < head_dim)
        {
            return Err(HalError::InvalidArgument(
                "rope_cached_f32 invalid shape".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .rope_cached_f32
            .ok_or_else(|| HalError::Unavailable("rope_cached_f32 not implemented".to_owned()))?;
        let (cos_ptr, sin_ptr) = cos_sin.map_or((std::ptr::null(), std::ptr::null()), |(c, s)| {
            (c.as_ptr(), s.as_ptr())
        });
        let (gamma_ptr, eps, unit_offset) =
            qk_norm.map_or((std::ptr::null(), 1e-6_f32, 0), |(g, e, u)| {
                (g.as_ptr(), e, i32::from(u))
            });
        let rc = unsafe {
            f(
                num_heads,
                head_dim,
                cos_ptr,
                sin_ptr,
                gamma_ptr,
                eps,
                unit_offset,
                qk.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "rope_cached_f32 returned {rc}"
            )));
        }
        Ok(())
    }

    /// Resident zero-copy F32 GEMV (`y = W_resident * x`) on GPU/Metal simdgroup kernel.
    pub fn gemv_f32_resident(
        &self,
        out_dim: usize,
        in_dim: usize,
        x: &[f32],
        weight: &HalResidentBuffer,
        y: &mut [f32],
    ) -> Result<(), HalError> {
        if out_dim == 0 || in_dim == 0 || x.len() < in_dim || y.len() < out_dim {
            return Err(HalError::InvalidArgument(
                "gemv_f32_resident buffer length mismatch".to_owned(),
            ));
        }
        let req_w = out_dim
            .checked_mul(in_dim)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| HalError::InvalidArgument("gemv_f32_resident weight size overflow".to_owned()))?;
        weight.validate_for(self.info.backend, HalBufferDtype::F32, req_w, "gemv_f32_resident(weight)")?;
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .gemv_f32_resident
            .ok_or_else(|| HalError::Unavailable("gemv_f32_resident not implemented".to_owned()))?;
        let rc = unsafe { f(out_dim, in_dim, x.as_ptr(), weight.handle(), y.as_mut_ptr()) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "gemv_f32_resident returned {rc}"
            )));
        }
        Ok(())
    }

    /// Resident zero-copy W8A32 GEMV on GPU/Metal simdgroup kernel.
    pub fn gemv_w8a32_resident(
        &self,
        shape: W8GemvShape,
        x: &[f32],
        weights: &HalResidentBuffer,
        scales: &HalResidentBuffer,
        y: &mut [f32],
    ) -> Result<(), HalError> {
        let W8GemvShape {
            out_dim,
            in_dim,
            group_size,
        } = shape;
        if out_dim == 0 || in_dim == 0 || x.len() < in_dim || y.len() < out_dim || group_size == 0 {
            return Err(HalError::InvalidArgument(
                "gemv_w8a32_resident buffer length mismatch".to_owned(),
            ));
        }
        let req_w = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| HalError::InvalidArgument("gemv_w8a32_resident w8 size overflow".to_owned()))?;
        let req_s = out_dim
            .checked_mul(in_dim.div_ceil(group_size))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| HalError::InvalidArgument("gemv_w8a32_resident scale size overflow".to_owned()))?;
        weights.validate_for(self.info.backend, HalBufferDtype::I8, req_w, "gemv_w8a32_resident(weights)")?;
        scales.validate_for(self.info.backend, HalBufferDtype::F32, req_s, "gemv_w8a32_resident(scales)")?;
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt.gemv_w8a32_resident.ok_or_else(|| {
            HalError::Unavailable("gemv_w8a32_resident not implemented".to_owned())
        })?;
        let rc = unsafe {
            f(
                out_dim,
                in_dim,
                group_size,
                x.as_ptr(),
                weights.handle(),
                scales.handle(),
                y.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "gemv_w8a32_resident returned {rc}"
            )));
        }
        Ok(())
    }

    /// Single-CommandBuffer fused SwiGLU MLP block (`gate + up -> silu_mul -> WHT -> down`) on GPU.
    pub fn swiglu_w8a32_fused(
        &self,
        spec: &FusedSwiGluW8<'_>,
        x_rot: &[f32],
        out: &mut [f32],
    ) -> Result<(), HalError> {
        if spec.hidden_dim == 0
            || spec.inter_dim == 0
            || x_rot.len() < spec.hidden_dim
            || out.len() < spec.hidden_dim
            || spec.group_size == 0
        {
            return Err(HalError::InvalidArgument(
                "swiglu_w8a32_fused buffer length mismatch".to_owned(),
            ));
        }
        let req_up_w = spec
            .inter_dim
            .checked_mul(spec.hidden_dim)
            .ok_or_else(|| HalError::InvalidArgument("swiglu_w8a32_fused gate/up w overflow".to_owned()))?;
        let req_up_s = spec
            .inter_dim
            .checked_mul(spec.hidden_dim.div_ceil(spec.group_size))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| HalError::InvalidArgument("swiglu_w8a32_fused gate/up s overflow".to_owned()))?;
        let req_dn_w = req_up_w;
        let req_dn_s = spec
            .hidden_dim
            .checked_mul(spec.inter_dim.div_ceil(spec.group_size))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| HalError::InvalidArgument("swiglu_w8a32_fused down s overflow".to_owned()))?;
        spec.gate_w.validate_for(self.info.backend, HalBufferDtype::I8, req_up_w, "swiglu(gate_w)")?;
        spec.gate_s.validate_for(self.info.backend, HalBufferDtype::F32, req_up_s, "swiglu(gate_s)")?;
        spec.up_w.validate_for(self.info.backend, HalBufferDtype::I8, req_up_w, "swiglu(up_w)")?;
        spec.up_s.validate_for(self.info.backend, HalBufferDtype::F32, req_up_s, "swiglu(up_s)")?;
        spec.down_w.validate_for(self.info.backend, HalBufferDtype::I8, req_dn_w, "swiglu(down_w)")?;
        spec.down_s.validate_for(self.info.backend, HalBufferDtype::F32, req_dn_s, "swiglu(down_s)")?;
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt.swiglu_w8a32_fused.ok_or_else(|| {
            HalError::Unavailable("swiglu_w8a32_fused not implemented".to_owned())
        })?;
        let rc = unsafe {
            f(
                spec.hidden_dim,
                spec.inter_dim,
                spec.group_size,
                spec.wht_block_size,
                x_rot.as_ptr(),
                spec.gate_w.handle(),
                spec.gate_s.handle(),
                spec.up_w.handle(),
                spec.up_s.handle(),
                spec.down_w.handle(),
                spec.down_s.handle(),
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "swiglu_w8a32_fused returned {rc}"
            )));
        }
        Ok(())
    }

    /// Matrix multiplication: `C[m, n] = A[m, k] * (trans_b ? B[n, k]^T : B[k, n])`.
    pub fn gemm_f32(
        &self,
        shape: GemmShape,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) -> Result<(), HalError> {
        let GemmShape { m, n, k, trans_b } = shape;
        if a.len() < m.saturating_mul(k)
            || b.len() < n.saturating_mul(k)
            || c.len() < m.saturating_mul(n)
        {
            return Err(HalError::InvalidArgument(format!(
                "gemm_f32 dimension mismatch: m={m}, n={n}, k={k}, a={}, b={}, c={}",
                a.len(),
                b.len(),
                c.len()
            )));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .gemm_f32
            .ok_or_else(|| HalError::Unavailable("gemm_f32 not implemented".to_owned()))?;
        let rc = unsafe { f(m, n, k, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), i32::from(trans_b)) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!("gemm_f32 returned {rc}")));
        }
        Ok(())
    }

    /// Fused W8A32 group-quantized GEMV (`.prism v2` core primitive).
    pub fn gemv_w8a32(
        &self,
        shape: W8GemvShape,
        x: &[f32],
        w_q8: &[i8],
        scales: &[f32],
        y: &mut [f32],
    ) -> Result<(), HalError> {
        let W8GemvShape {
            out_dim,
            in_dim,
            group_size,
        } = shape;
        if group_size == 0 || in_dim == 0 || out_dim == 0 {
            return Err(HalError::InvalidArgument(
                "gemv_w8a32 dimensions must be non-zero".to_owned(),
            ));
        }
        let groups_per_row = in_dim.div_ceil(group_size);
        if x.len() < in_dim
            || w_q8.len() < out_dim.saturating_mul(in_dim)
            || scales.len() < out_dim.saturating_mul(groups_per_row)
            || y.len() < out_dim
        {
            return Err(HalError::InvalidArgument(
                "gemv_w8a32 buffer length mismatch".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .gemv_w8a32
            .ok_or_else(|| HalError::Unavailable("gemv_w8a32 not implemented".to_owned()))?;
        let rc = unsafe {
            f(
                out_dim,
                in_dim,
                group_size,
                x.as_ptr(),
                w_q8.as_ptr(),
                scales.as_ptr(),
                y.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!("gemv_w8a32 returned {rc}")));
        }
        Ok(())
    }

    pub fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), HalError> {
        let n = x.len();
        if n == 0 || weight.len() != n || out.len() != n {
            return Err(HalError::InvalidArgument(
                "rmsnorm_f32 length mismatch".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .rmsnorm_f32
            .ok_or_else(|| HalError::Unavailable("rmsnorm_f32 not implemented".to_owned()))?;
        let rc = unsafe { f(n, x.as_ptr(), weight.as_ptr(), eps, out.as_mut_ptr()) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!("rmsnorm_f32 returned {rc}")));
        }
        Ok(())
    }

    pub fn layernorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), HalError> {
        let n = x.len();
        if n == 0
            || weight.len() != n
            || out.len() != n
            || bias.is_some_and(|b| b.len() != n)
        {
            return Err(HalError::InvalidArgument(
                "layernorm_f32 length mismatch".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .layernorm_f32
            .ok_or_else(|| HalError::Unavailable("layernorm_f32 not implemented".to_owned()))?;
        let bias_ptr = bias.map_or(std::ptr::null(), <[f32]>::as_ptr);
        let rc = unsafe { f(n, x.as_ptr(), weight.as_ptr(), bias_ptr, eps, out.as_mut_ptr()) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "layernorm_f32 returned {rc}"
            )));
        }
        Ok(())
    }

    pub fn silu_mul_f32(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), HalError> {
        let n = gate.len();
        if n == 0 || up.len() != n || out.len() != n {
            return Err(HalError::InvalidArgument(
                "silu_mul_f32 length mismatch".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .silu_mul_f32
            .ok_or_else(|| HalError::Unavailable("silu_mul_f32 not implemented".to_owned()))?;
        let rc = unsafe { f(n, gate.as_ptr(), up.as_ptr(), out.as_mut_ptr()) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!("silu_mul_f32 returned {rc}")));
        }
        Ok(())
    }

    pub fn gelu_f32(&self, x: &[f32], out: &mut [f32]) -> Result<(), HalError> {
        let n = x.len();
        if n == 0 || out.len() != n {
            return Err(HalError::InvalidArgument(
                "gelu_f32 length mismatch".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .gelu_f32
            .ok_or_else(|| HalError::Unavailable("gelu_f32 not implemented".to_owned()))?;
        let rc = unsafe { f(n, x.as_ptr(), out.as_mut_ptr()) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!("gelu_f32 returned {rc}")));
        }
        Ok(())
    }

    pub fn softmax_f32(&self, x: &[f32], out: &mut [f32]) -> Result<(), HalError> {
        let n = x.len();
        if n == 0 || out.len() != n {
            return Err(HalError::InvalidArgument(
                "softmax_f32 length mismatch".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .softmax_f32
            .ok_or_else(|| HalError::Unavailable("softmax_f32 not implemented".to_owned()))?;
        let rc = unsafe { f(n, x.as_ptr(), out.as_mut_ptr()) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!("softmax_f32 returned {rc}")));
        }
        Ok(())
    }

    pub fn rope_f32(
        &self,
        num_heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
        qk: &mut [f32],
    ) -> Result<(), HalError> {
        if num_heads == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(2)
            || qk.len() < num_heads.saturating_mul(head_dim)
        {
            return Err(HalError::InvalidArgument(
                "rope_f32 invalid shape".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .rope_f32
            .ok_or_else(|| HalError::Unavailable("rope_f32 not implemented".to_owned()))?;
        let rc = unsafe { f(num_heads, head_dim, pos, theta, qk.as_mut_ptr()) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!("rope_f32 returned {rc}")));
        }
        Ok(())
    }

    /// In-place orthogonal Walsh-Hadamard transform (self-inverse: `WHT(WHT(x)) == x`).
    pub fn wht_block_f32(&self, block_size: usize, data: &mut [f32]) -> Result<(), HalError> {
        if block_size == 0
            || !block_size.is_power_of_two()
            || data.is_empty()
            || !data.len().is_multiple_of(block_size)
        {
            return Err(HalError::InvalidArgument(
                "wht_block_f32 requires power-of-two block_size dividing data.len()".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let f = vt
            .wht_block_f32
            .ok_or_else(|| HalError::Unavailable("wht_block_f32 not implemented".to_owned()))?;
        let rc = unsafe { f(data.len(), block_size, data.as_mut_ptr()) };
        if rc != 0 {
            return Err(HalError::KernelFailed(format!(
                "wht_block_f32 returned {rc}"
            )));
        }
        Ok(())
    }

    /// Volatile secure zeroing of a slice (for high-classification `no_disk_cache` slot release).
    pub fn secure_zero_f32(&self, buf: &mut [f32]) {
        if buf.is_empty() {
            return;
        }
        if let Some(vt) = self.vtable.vtable()
            && let Some(zero_fn) = vt.zero_memory
        {
            unsafe {
                zero_fn(buf.as_mut_ptr().cast::<c_void>(), std::mem::size_of_val(buf));
            }
            return;
        }
        unsafe {
            let ptr = buf.as_mut_ptr();
            for i in 0..buf.len() {
                std::ptr::write_volatile(ptr.add(i), 0.0);
            }
        }
    }

    /// Volatile secure zeroing of raw bytes.
    pub fn secure_zero_bytes(&self, buf: &mut [u8]) {
        if buf.is_empty() {
            return;
        }
        if let Some(vt) = self.vtable.vtable()
            && let Some(zero_fn) = vt.zero_memory
        {
            unsafe {
                zero_fn(buf.as_mut_ptr().cast::<c_void>(), buf.len());
            }
            return;
        }
        unsafe {
            let ptr = buf.as_mut_ptr();
            for i in 0..buf.len() {
                std::ptr::write_volatile(ptr.add(i), 0);
            }
        }
    }
}

/// Pre-allocated activation scratchpad (static coloring, zero runtime `malloc`).
pub struct ActivationArena {
    storage: Vec<f32>,
}

impl ActivationArena {
    pub fn with_capacity_f32(elements: usize) -> Self {
        Self {
            storage: vec![0.0; elements],
        }
    }

    pub const fn capacity_f32(&self) -> usize {
        self.storage.len()
    }

    pub fn slice_mut(&mut self, offset: usize, len: usize) -> Result<&mut [f32], HalError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| HalError::InvalidArgument("arena slice overflow".to_owned()))?;
        if end > self.storage.len() {
            return Err(HalError::InvalidArgument(format!(
                "arena capacity {} exceeded by range {}..{}",
                self.storage.len(),
                offset,
                end
            )));
        }
        Ok(&mut self.storage[offset..end])
    }

    pub fn secure_zero(&mut self, device: &HalDevice) {
        device.secure_zero_f32(&mut self.storage);
    }
}

/// Truthful dynamic load & probe status for one out-of-tree GPU plugin (`cuda`/`vulkan`/`rocm`/`cann`).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuPluginProbeRecord {
    pub backend: AccelBackend,
    pub candidate_filenames: &'static [&'static str],
    pub discovered_path: Option<std::path::PathBuf>,
    pub loaded: bool,
    pub device_info: Option<HalDeviceInfo>,
    pub diagnostic: Option<String>,
}

/// Truthful dynamic load & probe status for one native NPU coprocessor plugin.
#[derive(Debug, Clone, PartialEq)]
pub struct CoprocPluginProbeRecord {
    pub backend: prism_protocol::CoprocBackend,
    pub candidate_filenames: Vec<String>,
    pub discovered_path: Option<std::path::PathBuf>,
    pub loaded: bool,
    pub caps: Option<CoprocCaps>,
    pub diagnostic: Option<String>,
}

/// Complete truthful dynamic plugin inventory across GPU (`cuda`/`vulkan`/`rocm`/`cann`) and 7 NPU backends.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendPluginInventory {
    pub gpu_plugins: Vec<GpuPluginProbeRecord>,
    pub coproc_plugins: Vec<CoprocPluginProbeRecord>,
}

impl BackendPluginInventory {
    #[must_use]
    pub fn loaded_gpu_count(&self) -> usize {
        self.gpu_plugins.iter().filter(|g| g.loaded).count()
    }

    #[must_use]
    pub fn loaded_coproc_count(&self) -> usize {
        self.coproc_plugins.iter().filter(|c| c.loaded).count()
    }
}

/// Searches `search_dirs` (or executable sibling directory when empty) and returns only out-of-tree
/// GPU plugins (`cuda`, `vulkan`, `rocm`, `cann`) that genuinely passed `dlopen` + `probe_device`.
#[must_use]
pub fn discover_available_gpu_plugins(
    search_dirs: &[&Path],
) -> Vec<(AccelBackend, std::path::PathBuf)> {
    LoadedHalVTable::discover_available_gpu_plugins(search_dirs)
}

/// Probes all 4 dynamic GPU plugins (`cuda`, `vulkan`, `rocm`, `cann`) and all 7 native NPU plugins,
/// reporting exact dynamic load/probe status without ever faking availability for unloaded backends.
#[must_use]
pub fn probe_backend_plugin_inventory(search_dirs: &[&Path]) -> BackendPluginInventory {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let mut dirs: Vec<&Path> = search_dirs.to_vec();
    if dirs.is_empty()
        && let Some(ref ed) = exe_dir
    {
        dirs.push(ed.as_path());
    }

    let gpu_backends = [
        AccelBackend::Cuda,
        AccelBackend::Vulkan,
        AccelBackend::Rocm,
        AccelBackend::Cann,
    ];
    let mut gpu_plugins = Vec::with_capacity(gpu_backends.len());
    for backend in gpu_backends {
        let candidate_filenames = LoadedHalVTable::plugin_candidate_filenames(backend);
        let mut found: Option<(&Path, std::path::PathBuf)> = None;
        for dir in &dirs {
            if let Some(p) = candidate_filenames
                .iter()
                .map(|name| dir.join(name))
                .find(|p| p.is_file())
            {
                found = Some((*dir, p));
                break;
            }
        }
        let record = match found {
            None => GpuPluginProbeRecord {
                backend,
                candidate_filenames,
                discovered_path: None,
                loaded: false,
                device_info: None,
                diagnostic: Some(format!(
                    "plugin for {backend:?} not found (checked {})",
                    candidate_filenames.join(", ")
                )),
            },
            Some((dir, path)) => match LoadedHalVTable::load_plugin_checked(dir, backend) {
                Ok(loaded) => match probe_vtable(&loaded) {
                    Ok((info, _)) => GpuPluginProbeRecord {
                        backend,
                        candidate_filenames,
                        discovered_path: Some(path),
                        loaded: true,
                        device_info: Some(info),
                        diagnostic: None,
                    },
                    Err(err) => GpuPluginProbeRecord {
                        backend,
                        candidate_filenames,
                        discovered_path: Some(path),
                        loaded: false,
                        device_info: None,
                        diagnostic: Some(err.to_string()),
                    },
                },
                Err(err) => GpuPluginProbeRecord {
                    backend,
                    candidate_filenames,
                    discovered_path: Some(path),
                    loaded: false,
                    device_info: None,
                    diagnostic: Some(err),
                },
            },
        };
        gpu_plugins.push(record);
    }

    let mut coproc_plugins = Vec::with_capacity(ALL_COPROC_BACKENDS.len());
    for backend in ALL_COPROC_BACKENDS {
        let candidate_filenames = CoprocRuntime::plugin_candidate_filenames(backend);
        let (discovered_path, res) = CoprocRuntime::try_load_checked_in_dirs(backend, &dirs);
        let record = match res {
            Ok(rt) => CoprocPluginProbeRecord {
                backend,
                candidate_filenames,
                discovered_path,
                loaded: rt.is_available(),
                caps: rt.caps().cloned(),
                diagnostic: None,
            },
            Err(err) => CoprocPluginProbeRecord {
                backend,
                candidate_filenames,
                discovered_path,
                loaded: false,
                caps: None,
                diagnostic: Some(err),
            },
        };
        coproc_plugins.push(record);
    }

    BackendPluginInventory {
        gpu_plugins,
        coproc_plugins,
    }
}

fn probe_vtable(loaded: &LoadedHalVTable) -> Result<(HalDeviceInfo, HalTopologyProbeHint), HalError> {
    let vt = loaded
        .vtable()
        .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
    if vt.abi_version != PRISM_HAL_ABI_VERSION {
        return Err(HalError::Unavailable(format!(
            "HAL ABI version mismatch: expected {}, got {}",
            PRISM_HAL_ABI_VERSION, vt.abi_version
        )));
    }
    let probe = vt
        .probe_device
        .ok_or_else(|| HalError::Unavailable("probe_device missing in HAL vtable".to_owned()))?;
    let mut raw = PrismHalDeviceInfoRaw {
        abi_version: 0,
        backend_kind: 0,
        total_memory_bytes: 0,
        available_memory_bytes: 0,
        safe_mem_budget_bytes: 0,
        est_bandwidth_gbps: 0.0,
        is_unified_memory: 0,
        weight_layout_ver: 0,
        supports_hw_fp8: 0,
        supports_hw_nvfp4: 0,
        supports_w4_kernel: 0,
        supports_metal4_tensor_ops: 0,
        supports_graph_capture: 0,
        arch_tag: [0; 32],
        device_name: [0; 128],
        memory_domain_kind: 0,
        numa_node_id: 0,
        device_uuid: [0; 16],
    };
    let rc = unsafe { probe(&mut raw) };
    if rc != 0 {
        return Err(HalError::KernelFailed(format!("probe_device returned {rc}")));
    }
    if raw.abi_version != PRISM_HAL_ABI_VERSION {
        return Err(HalError::Unavailable(format!(
            "HAL device probe ABI mismatch: expected {}, got {}",
            PRISM_HAL_ABI_VERSION, raw.abi_version
        )));
    }
    let info = HalDeviceInfo {
        abi_version: raw.abi_version,
        backend: decode_backend_kind(raw.backend_kind),
        total_memory_bytes: raw.total_memory_bytes,
        available_memory_bytes: raw.available_memory_bytes,
        safe_mem_budget_bytes: raw.safe_mem_budget_bytes,
        est_bandwidth_gbps: raw.est_bandwidth_gbps,
        is_unified_memory: raw.is_unified_memory != 0,
        weight_layout_ver: raw.weight_layout_ver,
        supports_hw_fp8: raw.supports_hw_fp8 != 0,
        supports_hw_nvfp4: raw.supports_hw_nvfp4 != 0,
        supports_w4_kernel: raw.supports_w4_kernel != 0,
        supports_metal4_tensor_ops: raw.supports_metal4_tensor_ops != 0,
        supports_graph_capture: raw.supports_graph_capture != 0,
        arch_tag: decode_c_str(&raw.arch_tag, "unknown"),
        device_name: decode_c_str(&raw.device_name, "Unknown Device"),
    };
    let hint = HalTopologyProbeHint {
        memory_domain_kind: HalMemoryDomainKind::from_raw(raw.memory_domain_kind),
        numa_node_id: raw.numa_node_id,
        device_uuid: (raw.device_uuid != [0_u8; 16]).then_some(raw.device_uuid),
    };
    Ok((info, hint))
}

#[cfg(test)]
mod tests {
    use prism_protocol::AccelBackend;

    use super::{
        ActivationArena, GemmShape, HalDevice, HalPosition3D, HalStateKind, HalVerifyMaskMode,
        W8GemvShape,
    };
    use crate::shm::{PosixShmRegion, ShmRegion};

    #[test]
    fn cpu_and_auto_hal_kernels_are_numerically_consistent() -> Result<(), Box<dyn std::error::Error>> {
        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let auto = HalDevice::initialize(AccelBackend::Auto, None)?;
        assert!(cpu.info().total_memory_bytes > 0);
        assert!(auto.info().total_memory_bytes > 0);

        // GEMM (large enough to exercise Metal GPU path on Apple Silicon)
        let (m, n, k) = (64, 64, 64);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let mut c_cpu = vec![0.0; m * n];
        let mut c_auto = vec![0.0; m * n];
        let gemm_shape = GemmShape { m, n, k, trans_b: true };
        cpu.gemm_f32(gemm_shape, &a, &b, &mut c_cpu)?;
        auto.gemm_f32(gemm_shape, &a, &b, &mut c_auto)?;
        for (x, y) in c_cpu.iter().zip(c_auto.iter()) {
            assert!((x - y).abs() < 1e-3, "gemm mismatch: cpu={x} auto={y}");
        }

        // WHT is orthogonal & self-inverse: WHT(WHT(x)) == x
        let orig = vec![1.0, -2.5, 3.25, 0.5, -1.0, 4.0, 0.0, 2.0];
        let mut buf = orig.clone();
        cpu.wht_block_f32(8, &mut buf)?;
        cpu.wht_block_f32(8, &mut buf)?;
        for (o, r) in orig.iter().zip(buf.iter()) {
            assert!((o - r).abs() < 1e-5, "wht self-inverse failed: {o} vs {r}");
        }

        // W8A32 GEMV vs CPU/Auto
        let (out_dim, in_dim, group_size) = (512, 512, 64);
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let w_q8: Vec<i8> = (0..out_dim * in_dim).map(|i| ((i % 17) as i8) - 8).collect();
        let scales = vec![0.05_f32; out_dim * (in_dim / group_size)];
        let mut y_cpu = vec![0.0; out_dim];
        let mut y_auto = vec![0.0; out_dim];
        let w8_shape = W8GemvShape { out_dim, in_dim, group_size };
        cpu.gemv_w8a32(w8_shape, &x, &w_q8, &scales, &mut y_cpu)?;
        auto.gemv_w8a32(w8_shape, &x, &w_q8, &scales, &mut y_auto)?;
        for (a_val, b_val) in y_cpu.iter().zip(y_auto.iter()) {
            assert!((a_val - b_val).abs() < 1e-3, "gemv_w8 mismatch: {a_val} vs {b_val}");
        }

        // Resident Metal simdgroup GEMV consistency check (when Metal is active)
        if let (Some(w_buf), Some(s_buf)) = (
            auto.register_i8_buffer(&w_q8),
            auto.register_f32_buffer(&scales),
        ) {
            let mut y_res = vec![0.0; out_dim];
            auto.gemv_w8a32_resident(w8_shape, &x, &w_buf, &s_buf, &mut y_res)?;
            for (a_val, b_val) in y_cpu.iter().zip(y_res.iter()) {
                assert!(
                    (a_val - b_val).abs() < 1e-3,
                    "resident gemv_w8 mismatch: {a_val} vs {b_val}"
                );
            }
        }
        if let Some(b_buf) = auto.register_f32_buffer(&b) {
            let mut y_ref = vec![0.0; n];
            let mut y_res = vec![0.0; n];
            cpu.gemm_f32(GemmShape { m: 1, n, k, trans_b: true }, &a[..k], &b, &mut y_ref)?;
            auto.gemv_f32_resident(n, k, &a[..k], &b_buf, &mut y_res)?;
            for (a_val, b_val) in y_ref.iter().zip(y_res.iter()) {
                assert!(
                    (a_val - b_val).abs() < 1e-3,
                    "resident gemv_f32 mismatch: {a_val} vs {b_val}"
                );
            }
        }

        // ABI 200 W4A32 CPU vs Metal resident consistency check
        let w_q4_packed: Vec<u8> = (0..out_dim * (in_dim / 2))
            .map(|i| {
                let lo = ((i % 15) as u8) & 0x0F;
                let hi = (((i * 3) % 15) as u8) & 0x0F;
                lo | (hi << 4)
            })
            .collect();
        let mut y_w4_cpu = vec![0.0; out_dim];
        cpu.gemv_w4a32(w8_shape, &x, &w_q4_packed, &scales, &mut y_w4_cpu)?;
        if let (Some(w4_buf), Some(s_buf)) = (
            auto.register_u8_buffer(&w_q4_packed),
            auto.register_f32_buffer(&scales),
        ) {
            let mut y_w4_res = vec![0.0; out_dim];
            auto.gemv_w4a32_resident(w8_shape, &x, &w4_buf, &s_buf, &mut y_w4_res)?;
            for (a_val, b_val) in y_w4_cpu.iter().zip(y_w4_res.iter()) {
                assert!(
                    (a_val - b_val).abs() < 1e-3,
                    "resident gemv_w4 mismatch: {a_val} vs {b_val}"
                );
            }
        }

        // ABI 200 precomputed cos/sin RoPE + QK-Norm consistency
        let mut qk = vec![1.0_f32, 2.0, -1.0, 0.5];
        let cos_row = [1.0_f32, 0.0];
        let sin_row = [0.0_f32, 1.0];
        let gamma = [1.0_f32; 4];
        cpu.rope_cached_f32(1, 4, Some((&cos_row, &sin_row)), Some((&gamma, 1e-6, false)), &mut qk)?;
        assert!(qk.iter().all(|v| v.is_finite()));
        assert!(auto.info().safe_mem_budget_bytes > 0);
        assert!(auto.info().supports_w4_kernel);
        assert!(auto.profile_gemm_crossover().m_cross > 0);

        // Secure zeroing on ActivationArena
        let mut arena = ActivationArena::with_capacity_f32(32);
        arena.slice_mut(0, 32)?.fill(42.0);
        arena.secure_zero(&cpu);
        assert!(arena.slice_mut(0, 32)?.iter().all(|&v| v == 0.0));
        Ok(())
    }

    #[test]
    fn posix_shm_roundtrip_and_cleanup() -> Result<(), Box<dyn std::error::Error>> {
        let name = format!("/prism_hal_test_{}", std::process::id());
        let mut writer = PosixShmRegion::create(&name, 4096)?;
        writer.as_mut_slice()[..5].copy_from_slice(b"prism");
        let reader = PosixShmRegion::open(&name, 4096)?;
        assert_eq!(&reader.as_slice()[..5], b"prism");
        drop(reader);
        drop(writer);

        let name2 = format!("prism_hal_test_shm_{}", std::process::id());
        let mut writer2 = ShmRegion::create(&name2, 2048)?;
        assert_eq!(writer2.len(), 2048);
        assert!(!writer2.is_empty());
        writer2.as_mut_slice()[..4].copy_from_slice(b"v200");
        assert!(ShmRegion::create(&name2, 2048).is_err());
        let reader2 = ShmRegion::open(&name2, 2048)?;
        assert_eq!(&reader2.as_slice()[..4], b"v200");
        // Reject oversized mapping against smaller backing shm segment (prevents SIGBUS; >16KB Apple Silicon VM page).
        assert!(ShmRegion::open(&name2, 65_536).is_err());
        writer2.write_u64_atomic(16, 0x1122_3344_5566_7788)?;
        assert_eq!(reader2.read_u64_atomic(16)?, 0x1122_3344_5566_7788);
        writer2.write_u32_atomic(24, 0xCAFE_BABE)?;
        assert_eq!(reader2.read_u32_atomic(24)?, 0xCAFE_BABE);
        drop(reader2);
        drop(writer2);
        assert!(ShmRegion::create("", 64).is_err());
        Ok(())
    }

    #[test]
    fn abi_v200_health_verify_mask_state_kind_and_position_3d()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(HalStateKind::GqaPaged.as_raw(), 0);
        assert_eq!(HalStateKind::SwaRing.as_raw(), 1);
        assert_eq!(HalStateKind::LinearRecur.as_raw(), 2);
        assert_eq!(HalStateKind::MlaLatent.as_raw(), 3);
        assert_eq!(HalStateKind::try_from(3)?, HalStateKind::MlaLatent);
        assert!(HalStateKind::try_from(99).is_err());

        assert_eq!(HalVerifyMaskMode::None.as_raw(), 0);
        assert_eq!(HalVerifyMaskMode::Causal.as_raw(), 1);
        assert_eq!(HalVerifyMaskMode::TreeMask.as_raw(), 2);
        assert_eq!(HalVerifyMaskMode::try_from(2)?, HalVerifyMaskMode::TreeMask);
        assert!(HalVerifyMaskMode::try_from(7).is_err());

        let text_pos = HalPosition3D::from_text(&[0, 1, 2])?;
        assert!(!text_pos.is_multimodal());
        assert_eq!(text_pos.total_tokens(), 3);
        assert_eq!(text_pos.position_ids_3d().len(), 9);
        assert_eq!(text_pos.token_coords(1), Some([1, 1, 1]));

        let mm_pos = HalPosition3D::from_3d(&[0, 0, 1], &[0, 1, 0], &[0, 2, 0])?;
        assert!(mm_pos.is_multimodal());
        assert_eq!(mm_pos.axis_temporal(), &[0, 0, 1]);
        assert_eq!(mm_pos.axis_height(), &[0, 1, 0]);
        assert_eq!(mm_pos.axis_width(), &[0, 2, 0]);
        assert_eq!(mm_pos.token_coords(1), Some([0, 1, 2]));
        assert_eq!(mm_pos.token_coords(3), None);
        assert!(HalPosition3D::from_3d(&[0, 1], &[0], &[0, 1]).is_err());
        assert!(HalPosition3D::from_planar(vec![0; 5], 2, false).is_err());

        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let auto = HalDevice::initialize(AccelBackend::Auto, None)?;
        let mut devices = vec![cpu, auto];
        if let Ok(metal) = HalDevice::initialize(AccelBackend::Metal, None) {
            devices.push(metal);
        }
        for dev in &devices {
            let health = dev.query_device_health()?;
            assert!(health.healthy);
            assert!(health.temp_celsius.is_finite());
            assert_eq!(health.ecc_uncorrected_errors, 0);
            assert!(health.vram_total_bytes > 0);
            assert!(health.vram_used_bytes <= health.vram_total_bytes);
            assert!(dev.query_device_health_for(-1).is_err());
            assert!(dev.verify_tree_mask_support(HalVerifyMaskMode::None));
            assert!(dev.verify_tree_mask_support(HalVerifyMaskMode::Causal));
            if matches!(dev.backend(), AccelBackend::Metal | AccelBackend::Cuda) {
                assert!(dev.verify_tree_mask_support(HalVerifyMaskMode::TreeMask));
            } else {
                assert!(!dev.verify_tree_mask_support(HalVerifyMaskMode::TreeMask));
            }
        }

        // Resident buffer OOB & dtype confusion must be rejected in Safe Rust
        if let Ok(metal) = HalDevice::initialize(AccelBackend::Metal, None)
            && let (Some(tiny_w), Some(tiny_s)) = (
                metal.register_i8_buffer(&[1_i8; 16]),
                metal.register_f32_buffer(&[1.0_f32; 2]),
            )
        {
            let mut out = vec![0.0_f32; 16];
            let x_big = vec![1.0_f32; 32];
            assert!(
                metal
                    .gemv_w8a32_resident(
                        W8GemvShape {
                            out_dim: 16,
                            in_dim: 32,
                            group_size: 16,
                        },
                        &x_big,
                        &tiny_w,
                        &tiny_s,
                        &mut out,
                    )
                    .is_err(),
                "must reject undersized GPU resident weight buffer"
            );
            assert!(
                metal
                    .gemv_f32_resident(4, 4, &x_big[..4], &tiny_w, &mut out[..4])
                    .is_err(),
                "must reject I8 buffer passed as F32 resident buffer"
            );
        }

        // GGML native block GEMV consistency check (zero double-quantization path)
        let mut q8_blk = vec![0u8; 34 * 2];
        // row 0: scale = 1.0 (0x3C00), all qs = 2
        q8_blk[0] = 0x00;
        q8_blk[1] = 0x3C;
        q8_blk[2..34].fill(2);
        // row 1: scale = 0.5 (0x3800), all qs = -4 (0xFC)
        q8_blk[34] = 0x00;
        q8_blk[35] = 0x38;
        q8_blk[36..68].fill(0xFC);
        let x32 = vec![1.0_f32; 32];
        let mut y2 = [0.0_f32; 2];
        crate::gemv_ggml_raw(crate::GgmlQuantKind::Q80, 2, 32, &q8_blk, &x32, &mut y2)?;
        assert!((y2[0] - 64.0).abs() < 1e-4);
        assert!((y2[1] + 64.0).abs() < 1e-4);
        assert!(crate::is_rotational_sysfs_flag("1\n"));
        assert!(!crate::is_rotational_sysfs_flag("0\n"));
        assert!(!crate::is_virtual_block_device(
            "/sys/devices/pci0000:00/0000:00:17.0/ata1/host0/target0:0:0/0:0:0:0/block/sda",
            Some("ATA     \n"),
            Some("WDC WD40EFAX-68JH4N0\n"),
        ));
        assert!(crate::is_virtual_block_device(
            "/sys/devices/LNXSYSTM:00/LNXSYBUS:00/ACPI0004:00/VMBUS:00/host0/target0:0:0/0:0:0:0/block/sda",
            Some("Msft    \n"),
            Some("Virtual Disk    \n"),
        ));
        assert!(crate::is_virtual_block_device(
            "/sys/devices/pci0000:00/0000:00:04.0/virtio1/block/vda",
            Some("0x1af4\n"),
            None,
        ));
        assert!(crate::is_virtual_block_device(
            "/sys/devices/pci0000:00/0000:00:10.0/host0/target0:0:0/0:0:0:0/block/sda",
            Some("VMware  \n"),
            Some("VMware Virtual S\n"),
        ));
        assert!(matches!(
            HalDevice::initialize(
                AccelBackend::Vulkan,
                Some(std::path::Path::new("/nonexistent-prism-hal"))
            ),
            Err(super::HalError::Unavailable(_))
        ));
        for backend in [
            AccelBackend::Cuda,
            AccelBackend::Rocm,
            AccelBackend::Cann,
            AccelBackend::Vulkan,
        ] {
            assert!(!crate::ffi::LoadedHalVTable::plugin_candidate_filenames(backend).is_empty());
            assert!(matches!(
                HalDevice::initialize(backend, Some(std::path::Path::new("/nonexistent-prism-hal"))),
                Err(super::HalError::Unavailable(_))
            ));
        }
        // Dummy plugin files must be discoverable by filename, yet fail cleanly during dlopen (never falsely claiming hardware).
        let unique_dir = std::env::temp_dir().join(format!(
            "prism_hal_plugin_probe_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&unique_dir)?;
        let rocm_name = crate::ffi::LoadedHalVTable::plugin_candidate_filenames(AccelBackend::Rocm)[0];
        let vulkan_name =
            crate::ffi::LoadedHalVTable::plugin_candidate_filenames(AccelBackend::Vulkan)[0];
        std::fs::write(unique_dir.join(rocm_name), b"not-a-valid-shared-lib")?;
        std::fs::write(unique_dir.join(vulkan_name), b"not-a-valid-shared-lib")?;
        let discovered = HalDevice::discover_plugin_backends(&unique_dir);
        assert!(discovered.iter().any(|(b, _)| *b == AccelBackend::Rocm));
        assert!(discovered.iter().any(|(b, _)| *b == AccelBackend::Vulkan));
        assert!(matches!(
            HalDevice::initialize(AccelBackend::Rocm, Some(&unique_dir)),
            Err(super::HalError::Unavailable(_))
        ));
        let _ = std::fs::remove_dir_all(&unique_dir);
        assert_eq!(devices[0].info().abi_version, super::PRISM_HAL_ABI_VERSION);
        assert_ne!(devices[0].device_uuid(), [0_u8; 16]);
        assert_eq!(
            devices[0].memory_domain_kind(),
            super::HalMemoryDomainKind::HostRam
        );
        if let Ok(metal) = HalDevice::initialize(AccelBackend::Metal, None) {
            assert_eq!(metal.info().abi_version, super::PRISM_HAL_ABI_VERSION);
            assert_ne!(metal.device_uuid(), [0_u8; 16]);
            assert_ne!(metal.device_uuid(), devices[0].device_uuid());
            assert_eq!(
                metal.memory_domain_kind(),
                super::HalMemoryDomainKind::UnifiedUma
            );
        }
        assert!(!devices[0].supports_fp8_resident());
        assert!(!devices[0].supports_nvfp4_resident());
        Ok(())
    }

    #[test]
    fn cpu_simd_ggml_and_w4_w8_match_reference_within_1e4()
    -> Result<(), Box<dyn std::error::Error>> {
        let arch = super::cpu_simd_arch_tag();
        assert!(!arch.is_empty());
        #[cfg(target_arch = "aarch64")]
        assert!(
            arch.starts_with("aarch64_neon"),
            "expected aarch64_neon arch tag on Apple Silicon, got {arch}"
        );

        let simd_kinds = [
            super::GgmlQuantKind::Q40,
            super::GgmlQuantKind::Q80,
            super::GgmlQuantKind::Q4K,
            super::GgmlQuantKind::Q6K,
            super::GgmlQuantKind::Mxfp4,
        ];
        for kind in simd_kinds {
            let in_dim = kind.block_elems() * 2;
            let out_dim = 5;
            let rb = kind.row_bytes(in_dim)?;
            let mut raw = vec![0u8; out_dim * rb];
            for (idx, byte) in raw.iter_mut().enumerate() {
                *byte = ((idx * 53 + 17) & 0xFF) as u8;
            }
            // Ensure deterministic finite f16 / E8M0 block scales (0x3800 = 0.5, 0x3400 = 0.25, 127 = 1.0)
            let bb = kind.block_bytes();
            let nb = in_dim / kind.block_elems();
            for row in 0..out_dim {
                for b in 0..nb {
                    let blk = &mut raw[row * rb + b * bb..row * rb + (b + 1) * bb];
                    match kind {
                        super::GgmlQuantKind::Mxfp4 => blk[0] = 126 + ((row + b) % 3) as u8,
                        super::GgmlQuantKind::Q4K => {
                            blk[0] = 0x00;
                            blk[1] = 0x38;
                            blk[2] = 0x00;
                            blk[3] = 0x34;
                        }
                        super::GgmlQuantKind::Q6K => {
                            blk[208] = 0x00;
                            blk[209] = 0x38;
                        }
                        _ => {
                            blk[0] = 0x00;
                            blk[1] = 0x38;
                        }
                    }
                }
            }
            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i % 13) as f32) - 6.0) * 0.125)
                .collect();
            let mut y_simd = vec![0.0_f32; out_dim];
            let mut y_ref = vec![0.0_f32; out_dim];

            let c_rc = unsafe {
                super::prism_hal_cpu_gemv_ggml_simd(
                    kind.ggml_type_id(),
                    out_dim,
                    in_dim,
                    x.as_ptr(),
                    raw.as_ptr(),
                    y_simd.as_mut_ptr(),
                )
            };
            assert_eq!(c_rc, 0, "C SIMD must handle {kind:?}");
            super::gemv_ggml_raw(kind, out_dim, in_dim, &raw, &x, &mut y_ref)?;
            for (r, (s, ref_v)) in y_simd.iter().zip(y_ref.iter()).enumerate() {
                assert!(
                    (s - ref_v).abs() < 1e-4,
                    "{kind:?} row {r} simd={s} vs ref={ref_v}"
                );
            }

            let mut y_wrap = vec![0.0_f32; out_dim];
            super::gemv_ggml_cpu_simd(kind, out_dim, in_dim, &raw, &x, &mut y_wrap)?;
            for (r, (w, ref_v)) in y_wrap.iter().zip(y_ref.iter()).enumerate() {
                assert!(
                    (w - ref_v).abs() < 1e-4,
                    "{kind:?} wrapper row {r} wrap={w} vs ref={ref_v}"
                );
            }
        }

        // Large-matrix multi-threaded SIMD path (out_dim >= 64, out_dim * in_dim >= 65536)
        {
            let kind = super::GgmlQuantKind::Q40;
            let (out_dim, in_dim) = (256_usize, 256_usize);
            let rb = kind.row_bytes(in_dim)?;
            let mut raw = vec![0u8; out_dim * rb];
            for (idx, b) in raw.iter_mut().enumerate() {
                *b = ((idx * 29 + 7) & 0xFF) as u8;
            }
            for row in 0..out_dim {
                for b in 0..(in_dim / 32) {
                    let off = row * rb + b * 18;
                    raw[off] = 0x00;
                    raw[off + 1] = 0x38;
                }
            }
            let x: Vec<f32> = (0..in_dim).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
            let mut y_simd = vec![0.0_f32; out_dim];
            let mut y_ref = vec![0.0_f32; out_dim];
            super::gemv_ggml_cpu_simd(kind, out_dim, in_dim, &raw, &x, &mut y_simd)?;
            super::gemv_ggml_raw(kind, out_dim, in_dim, &raw, &x, &mut y_ref)?;
            for (r, (s, rf)) in y_simd.iter().zip(y_ref.iter()).enumerate() {
                assert!((s - rf).abs() < 1e-4, "mt row {r}: {s} vs {rf}");
            }
        }

        // Unsupported GGML type must return -1 from C and cleanly fall back in Rust
        let unsupported_rc = unsafe {
            let dummy_x = [1.0_f32; 32];
            let dummy_w = [0_u8; 64];
            let mut dummy_y = [0.0_f32; 1];
            super::prism_hal_cpu_gemv_ggml_simd(
                999,
                1,
                32,
                dummy_x.as_ptr(),
                dummy_w.as_ptr(),
                dummy_y.as_mut_ptr(),
            )
        };
        assert_eq!(unsupported_rc, -1);

        let q3k_kind = super::GgmlQuantKind::Q3K;
        let q3k_in = 256_usize;
        let q3k_rb = q3k_kind.row_bytes(q3k_in)?;
        let mut q3k_raw = vec![0x12_u8; 2 * q3k_rb];
        for row in 0..2 {
            q3k_raw[row * q3k_rb + 108] = 0x00;
            q3k_raw[row * q3k_rb + 109] = 0x38;
        }
        let q3k_x = vec![0.25_f32; q3k_in];
        let mut q3k_y_wrap = [0.0_f32; 2];
        let mut q3k_y_ref = [0.0_f32; 2];
        super::gemv_ggml_cpu_simd(q3k_kind, 2, q3k_in, &q3k_raw, &q3k_x, &mut q3k_y_wrap)?;
        super::gemv_ggml_raw(q3k_kind, 2, q3k_in, &q3k_raw, &q3k_x, &mut q3k_y_ref)?;
        assert!((q3k_y_wrap[0] - q3k_y_ref[0]).abs() < 1e-5);
        assert!((q3k_y_wrap[1] - q3k_y_ref[1]).abs() < 1e-5);

        // W4A32 & W8A32 unaligned tail & odd group_size checks against pure scalar reference
        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        for &(out_dim, in_dim, group_size) in &[(3_usize, 73_usize, 17_usize), (4, 67, 64), (5, 128, 32)] {
            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i % 11) as f32) - 5.0) * 0.2)
                .collect();
            let gpr = in_dim.div_ceil(group_size);
            let scales: Vec<f32> = (0..out_dim * gpr)
                .map(|i| 0.05 + (i % 5) as f32 * 0.02)
                .collect();

            let w_q8: Vec<i8> = (0..out_dim * in_dim)
                .map(|i| ((i % 23) as i8) - 11)
                .collect();
            let mut y_w8 = vec![0.0_f32; out_dim];
            cpu.gemv_w8a32(W8GemvShape { out_dim, in_dim, group_size }, &x, &w_q8, &scales, &mut y_w8)?;
            for row in 0..out_dim {
                let mut ref_sum = 0.0_f32;
                for g in 0..gpr {
                    let start = g * group_size;
                    let end = (start + group_size).min(in_dim);
                    let mut p = 0.0_f32;
                    for j in start..end {
                        p += f32::from(w_q8[row * in_dim + j]) * x[j];
                    }
                    ref_sum += p * scales[row * gpr + g];
                }
                assert!(
                    (y_w8[row] - ref_sum).abs() < 1e-4,
                    "w8 ({out_dim},{in_dim},{group_size}) row {row}: {} vs {ref_sum}",
                    y_w8[row]
                );
            }

            let packed_row = in_dim.div_ceil(2);
            let w_q4: Vec<u8> = (0..out_dim * packed_row)
                .map(|i| {
                    let lo = (i % 16) as u8;
                    let hi = ((i * 5 + 3) % 16) as u8;
                    lo | (hi << 4)
                })
                .collect();
            let mut y_w4 = vec![0.0_f32; out_dim];
            cpu.gemv_w4a32(W8GemvShape { out_dim, in_dim, group_size }, &x, &w_q4, &scales, &mut y_w4)?;
            for row in 0..out_dim {
                let mut ref_sum = 0.0_f32;
                for g in 0..gpr {
                    let start = g * group_size;
                    let end = (start + group_size).min(in_dim);
                    let mut p = 0.0_f32;
                    let mut j = start;
                    while j + 1 < end {
                        let byte = w_q4[row * packed_row + (j >> 1)];
                        p += ((i32::from(byte & 0x0F) - 8) as f32) * x[j]
                            + ((i32::from(byte >> 4) - 8) as f32) * x[j + 1];
                        j += 2;
                    }
                    if j < end {
                        let byte = w_q4[row * packed_row + (j >> 1)];
                        p += ((i32::from(byte & 0x0F) - 8) as f32) * x[j];
                    }
                    ref_sum += p * scales[row * gpr + g];
                }
                assert!(
                    (y_w4[row] - ref_sum).abs() < 1e-4,
                    "w4 ({out_dim},{in_dim},{group_size}) row {row}: {} vs {ref_sum}",
                    y_w4[row]
                );
            }
        }

        // dot_i8_cpu_simd check
        let va: Vec<i8> = (0..99).map(|i| ((i % 17) as i8) - 8).collect();
        let vb: Vec<i8> = (0..99).map(|i| ((i % 13) as i8) - 6).collect();
        let expected_dot: i32 = va
            .iter()
            .zip(vb.iter())
            .map(|(&a, &b)| i32::from(a) * i32::from(b))
            .sum();
        assert_eq!(super::dot_i8_cpu_simd(&va, &vb)?, expected_dot);

        // Topology smoke check
        let topo_cpu = cpu.topology_info();
        assert_eq!(topo_cpu.memory_domain, super::MemoryDomain::HostRam(0));
        assert!(!topo_cpu.is_igpu);
        let auto = HalDevice::initialize(AccelBackend::Auto, None)?;
        let topo_auto = auto.topology_info();
        if auto.backend() == AccelBackend::Metal {
            assert_eq!(topo_auto.memory_domain, super::MemoryDomain::HostRam(0));
            assert!(topo_auto.is_igpu);
            assert!(!topo_cpu.is_same_physical_device(&topo_auto));
        }

        Ok(())
    }

    #[test]
    fn decode_floor_pinned_budget_and_numa_first_touch() -> Result<(), Box<dyn std::error::Error>> {
        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let auto = HalDevice::initialize(AccelBackend::Auto, None)?;

        // Must be a clean no-op on macOS/CPU/Metal when CUDA plugin symbol is absent
        cpu.set_moe_pinned_budget_bytes(8 * 1024 * 1024 * 1024);
        auto.set_moe_pinned_budget_bytes(0);

        let cpu_floor = cpu.measure_decode_floor_gbps()?;
        assert!(cpu_floor.is_finite() && cpu_floor > 0.0, "cpu_floor={cpu_floor}");

        let auto_floor = auto.measure_decode_floor_gbps()?;
        assert!(auto_floor.is_finite() && auto_floor > 0.0, "auto_floor={auto_floor}");

        // Reject 0-byte NUMA allocation, validate alignment + first-touch read/write roundtrip
        assert!(super::NumaFirstTouchBuffer::new(0, 0).is_err());
        let mut numa_buf = super::NumaFirstTouchBuffer::new(1024 * 1024, 0)?;
        assert_eq!(numa_buf.len(), 1024 * 1024);
        assert!(!numa_buf.is_empty());
        assert_eq!(numa_buf.numa_node(), 0);
        assert_eq!((numa_buf.as_ptr() as usize) % 64, 0);
        assert!(numa_buf.as_slice().iter().all(|&b| b == 0));
        let last = numa_buf.len() - 1;
        numa_buf.as_mut_slice()[0] = 0x5A;
        numa_buf.as_mut_slice()[last] = 0xA5;
        assert_eq!(numa_buf.as_slice()[0], 0x5A);
        assert_eq!(numa_buf.as_slice()[last], 0xA5);

        let _ = super::bind_current_thread_numa(0, 0);
        Ok(())
    }

    #[test]
    fn backend_plugin_inventory_truthfully_reports_unloaded_and_invalid_plugins()
    -> Result<(), Box<dyn std::error::Error>> {
        let missing = std::path::Path::new("/nonexistent-prism-plugin-dir");
        assert!(super::discover_available_gpu_plugins(&[missing]).is_empty());
        let inv = super::probe_backend_plugin_inventory(&[missing]);
        assert_eq!(inv.gpu_plugins.len(), 4);
        assert_eq!(inv.coproc_plugins.len(), 7);
        assert_eq!(inv.loaded_gpu_count(), 0);
        assert_eq!(inv.loaded_coproc_count(), 0);
        for g in &inv.gpu_plugins {
            assert!(!g.loaded);
            assert!(g.discovered_path.is_none());
            assert!(g.device_info.is_none());
            assert!(g.diagnostic.is_some());
        }
        for c in &inv.coproc_plugins {
            assert!(!c.loaded);
            assert!(c.discovered_path.is_none());
            assert!(c.caps.is_none());
            assert!(c.diagnostic.is_some());
        }

        // Bogus file on disk must still report loaded = false (never fake availability)
        let tmp_dir = std::env::temp_dir().join(format!(
            "prism_hal_inv_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir)?;
        let rocm_name = crate::ffi::LoadedHalVTable::plugin_candidate_filenames(AccelBackend::Rocm)
            .first()
            .copied()
            .ok_or("missing rocm candidate name")?;
        let fake_rocm = tmp_dir.join(rocm_name);
        std::fs::write(&fake_rocm, b"not a valid shared library")?;
        let npu_name = super::CoprocRuntime::plugin_filename(prism_protocol::CoprocBackend::IntelNpu);
        let fake_npu = tmp_dir.join(npu_name);
        std::fs::write(&fake_npu, b"not a valid npu plugin")?;

        assert!(super::discover_available_gpu_plugins(&[tmp_dir.as_path()]).is_empty());
        let inv2 = super::probe_backend_plugin_inventory(&[tmp_dir.as_path()]);
        let rocm_rec = inv2
            .gpu_plugins
            .iter()
            .find(|g| g.backend == AccelBackend::Rocm)
            .ok_or("missing rocm inventory entry")?;
        assert!(!rocm_rec.loaded);
        assert_eq!(rocm_rec.discovered_path.as_deref(), Some(fake_rocm.as_path()));
        assert!(rocm_rec.diagnostic.is_some());

        let intel_rec = inv2
            .coproc_plugins
            .iter()
            .find(|c| c.backend == prism_protocol::CoprocBackend::IntelNpu)
            .ok_or("missing intel_npu inventory entry")?;
        assert!(!intel_rec.loaded);
        assert_eq!(intel_rec.discovered_path.as_deref(), Some(fake_npu.as_path()));
        assert!(intel_rec.diagnostic.is_some());

        let _ = std::fs::remove_dir_all(&tmp_dir);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_ggml_gemv_byte_kernels_match_cpu_reference() -> Result<(), Box<dyn std::error::Error>> {
        use crate::ggml_quant::{GgmlQuantKind, gemv_ggml_raw};
        use crate::metal_graph::{
            METAL_ACT_SWIGLU, METAL_QUANT_GGML, MetalCausalGraph, MetalGraphConfig,
            MetalGraphLayerRef, MetalLayerKindRef, MetalWeightRef,
        };

        fn fill_ggml_tensor(
            kind: GgmlQuantKind,
            out_dim: usize,
            in_dim: usize,
            seed: usize,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            let rb = kind.row_bytes(in_dim)?;
            let bb = kind.block_bytes();
            let nb = in_dim / kind.block_elems();
            let mut raw = vec![0_u8; out_dim * rb];
            for (i, byte) in raw.iter_mut().enumerate() {
                *byte = ((i.wrapping_mul(37).wrapping_add(seed)) & 0xFF) as u8;
            }
            for r in 0..out_dim {
                for b in 0..nb {
                    let blk = &mut raw[r * rb + b * bb..r * rb + (b + 1) * bb];
                    match kind {
                        GgmlQuantKind::F32 => {
                            let val = (((r + b + seed) % 13) as f32 - 6.0) * 0.05;
                            blk.copy_from_slice(&val.to_le_bytes());
                        }
                        GgmlQuantKind::F16 => {
                            // small finite FP16 (exp 12..14)
                            let sign = ((r + b) & 1) as u16;
                            let bits = (sign << 15) | (13_u16 << 10) | (((r * 19 + b) & 0x3FF) as u16);
                            blk.copy_from_slice(&bits.to_le_bytes());
                        }
                        GgmlQuantKind::Bf16 => {
                            let sign = ((r + b) & 1) as u16;
                            let bits = (sign << 15) | (124_u16 << 7) | (((r * 7 + b) & 0x7F) as u16);
                            blk.copy_from_slice(&bits.to_le_bytes());
                        }
                        GgmlQuantKind::Mxfp4 => blk[0] = 123 + ((r + b) % 3) as u8,
                        GgmlQuantKind::Q2K => {
                            blk[80] = 0x00;
                            blk[81] = 0x2C;
                            blk[82] = 0x00;
                            blk[83] = 0x28;
                        }
                        GgmlQuantKind::Q3K => {
                            blk[108] = 0x00;
                            blk[109] = 0x2C;
                        }
                        GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
                            blk[0] = 0x00;
                            blk[1] = 0x2C;
                            blk[2] = 0x00;
                            blk[3] = 0x28;
                        }
                        GgmlQuantKind::Q6K => {
                            blk[208] = 0x00;
                            blk[209] = 0x2C;
                        }
                        GgmlQuantKind::Q41 | GgmlQuantKind::Q51 => {
                            blk[0] = 0x00;
                            blk[1] = 0x2E;
                            blk[2] = 0x00;
                            blk[3] = 0x28;
                        }
                        GgmlQuantKind::Iq2Xxs | GgmlQuantKind::Iq2Xs | GgmlQuantKind::Iq2S | GgmlQuantKind::Iq1S => {
                            blk[0] = 0x00;
                            blk[1] = 0x2C;
                        }
                        GgmlQuantKind::Iq3Xxs => {
                            blk[0] = 0x00;
                            blk[1] = 0x1C;
                        }
                        GgmlQuantKind::Iq3S => {
                            blk[0] = 0x00;
                            blk[1] = 0x18;
                        }
                        GgmlQuantKind::Iq1M => {
                            blk[49] &= 0x0F;
                            blk[51] &= 0x0F;
                            blk[53] = (blk[53] & 0x0F) | 0xC0;
                            blk[55] = (blk[55] & 0x0F) | 0x20;
                        }
                        GgmlQuantKind::Tq10 => {
                            blk[52] = 0x00;
                            blk[53] = 0x2E;
                        }
                        GgmlQuantKind::Tq20 => {
                            blk[64] = 0x00;
                            blk[65] = 0x2E;
                        }
                        GgmlQuantKind::Q40
                        | GgmlQuantKind::Q50
                        | GgmlQuantKind::Q80
                        | GgmlQuantKind::Iq4Nl
                        | GgmlQuantKind::Iq4Xs => {
                            blk[0] = 0x00;
                            blk[1] = 0x2E;
                        }
                    }
                }
            }
            Ok(raw)
        }

        fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
            let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0_f32 / (ms + eps).sqrt();
            x.iter().zip(w).map(|(&a, &b)| a * inv * b).collect()
        }

        // Exact FP16-representable embed values (`m / 8.0`) avoid FP16 embedding rounding differences.
        // hidden=512 exercises multi-tile k0={0, 256} and ggml_tile_byte_offset on GPU.
        let hidden = 512_usize;
        let inter = 512_usize;
        let vocab = 16_usize;
        let eps = 1e-6_f32;
        let cfg = MetalGraphConfig {
            vocab_size: vocab,
            hidden_size: hidden,
            intermediate_size: inter,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 8,
            group_size: 64,
            wht_block_size: 1,
            rms_norm_eps: eps,
            rope_theta: 10000.0,
            quant_mode: METAL_QUANT_GGML,
            act_kind: METAL_ACT_SWIGLU,
            embed_scale: 1.0,
            ..Default::default()
        };

        let embed: Vec<f32> = (0..vocab * hidden)
            .map(|i| (((i % 15) as f32) - 7.0) * 0.125)
            .collect();
        let norm_one = vec![1.0_f32; hidden];

        // Isolate g_gemv_ggml_4sg and g_gemm_ggml_batch across ALL 25 GGML formats by keeping layer weights at zero scale
        // so residual x remains equal to embed[tok] and lm_head exercises each format directly.
        let zero_q4k_h = vec![0_u8; hidden * GgmlQuantKind::Q4K.row_bytes(hidden)?];
        let zero_q4k_kv = vec![0_u8; 128 * GgmlQuantKind::Q4K.row_bytes(hidden)?];
        let zero_layer = MetalGraphLayerRef {
            input_norm: &norm_one,
            kind: MetalLayerKindRef::FullAttention {
                q: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h },
                q_b: None,
                k: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_kv },
                k_b: None,
                v: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_kv },
                v_b: None,
                o: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h },
                o_b: None,
                q_norm: None,
                k_norm: None,
                sliding_window: 0,
                num_kv_heads: 2,
                head_dim: 64,
                partial_rotary_dim: None,
                rope_theta: 10000.0,
            },
            post_attn_norm: &norm_one,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: inter as u32,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h }),
            up: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h }),
            down: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &zero_q4k_h }),
            gemma4_moe: None,
            gemma4_ple: None,
        };

        let all_kinds = [
            GgmlQuantKind::F32,
            GgmlQuantKind::F16,
            GgmlQuantKind::Bf16,
            GgmlQuantKind::Q40,
            GgmlQuantKind::Q41,
            GgmlQuantKind::Q50,
            GgmlQuantKind::Q51,
            GgmlQuantKind::Q80,
            GgmlQuantKind::Q2K,
            GgmlQuantKind::Q3K,
            GgmlQuantKind::Q4K,
            GgmlQuantKind::Q5K,
            GgmlQuantKind::Q6K,
            GgmlQuantKind::Iq2Xxs,
            GgmlQuantKind::Iq2Xs,
            GgmlQuantKind::Iq3Xxs,
            GgmlQuantKind::Iq1S,
            GgmlQuantKind::Iq4Nl,
            GgmlQuantKind::Iq3S,
            GgmlQuantKind::Iq2S,
            GgmlQuantKind::Iq4Xs,
            GgmlQuantKind::Iq1M,
            GgmlQuantKind::Tq10,
            GgmlQuantKind::Tq20,
            GgmlQuantKind::Mxfp4,
        ];
        let tok = 3_usize;
        let f_norm = rmsnorm(&embed[tok * hidden..(tok + 1) * hidden], &norm_one, eps);
        let mut id_f32 = vec![0_u8; hidden * hidden * 4];
        for i in 0..hidden {
            let off = (i * hidden + i) * 4;
            id_f32[off..off + 4].copy_from_slice(&1.0_f32.to_le_bytes());
        }
        let mut lm_f32 = vec![0_u8; vocab * hidden * 4];
        for r in 0..vocab {
            for c in 0..hidden {
                let off = (r * hidden + c) * 4;
                let val = ((((r * 7 + c * 3 + 5) % 17) as f32) - 8.0) * 0.05;
                lm_f32[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        let act_tok: Vec<f32> = f_norm
            .iter()
            .map(|&v| {
                let sig = 1.0_f32 / (1.0_f32 + (-v).exp());
                (v * sig) * v
            })
            .collect();

        for (idx, &kind) in all_kinds.iter().enumerate() {
            let lm_w = fill_ggml_tensor(kind, vocab, hidden, 10 + idx)?;
            let graph = MetalCausalGraph::create(
                cfg,
                &embed,
                &norm_one,
                Some(MetalWeightRef::Ggml { kind, weights: &lm_w }),
                &[zero_layer],
            )?;
            let mut gpu_logits = vec![0.0_f32; vocab];
            let gpu_argmax = graph.forward_token(tok as u32, 0, Some(&mut gpu_logits))?;

            let mut cpu_logits = vec![0.0_f32; vocab];
            gemv_ggml_raw(kind, vocab, hidden, &lm_w, &f_norm, &mut cpu_logits)?;

            let max_diff = gpu_logits
                .iter()
                .zip(&cpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "Metal GGML {kind:?} GEMV mismatch: max_diff={max_diff} (gpu={gpu_logits:?} vs cpu={cpu_logits:?})"
            );
            let mut cpu_argmax = 0_u32;
            for (i, &val) in cpu_logits.iter().enumerate() {
                if val > cpu_logits[cpu_argmax as usize] {
                    cpu_argmax = i as u32;
                }
            }
            assert_eq!(gpu_argmax, cpu_argmax, "argmax mismatch on {kind:?}");

            // Exercise BOTH g_gemv_ggml_4sg and g_gemm_ggml_batch (`down` weight in [1, tok] prefill)
            // directly on `kind`, verifying decode == batch == CPU reference (< 1e-3).
            let down_w = fill_ggml_tensor(kind, hidden, inter, 200 + idx)?;
            let batch_layer = MetalGraphLayerRef {
                gate: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::F32, weights: &id_f32 }),
                up: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::F32, weights: &id_f32 }),
                down: Some(MetalWeightRef::Ggml { kind, weights: &down_w }),
                ..zero_layer
            };
            let batch_graph = MetalCausalGraph::create(
                cfg,
                &embed,
                &norm_one,
                Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::F32, weights: &lm_f32 }),
                &[batch_layer],
            )?;
            let mut layer_dec_logits = vec![0.0_f32; vocab];
            let layer_dec_arg = batch_graph.forward_token(tok as u32, 0, Some(&mut layer_dec_logits))?;
            batch_graph.reset_kv(true);
            let mut layer_pf_logits = vec![0.0_f32; vocab];
            let layer_pf_arg = batch_graph.prefill_tokens(&[1, tok as u32], 0, Some(&mut layer_pf_logits))?;

            let mut cpu_mlp = vec![0.0_f32; hidden];
            gemv_ggml_raw(kind, hidden, inter, &down_w, &act_tok, &mut cpu_mlp)?;
            let x_final: Vec<f32> = embed[tok * hidden..(tok + 1) * hidden]
                .iter()
                .zip(&cpu_mlp)
                .map(|(a, b)| a + b)
                .collect();
            let f_final = rmsnorm(&x_final, &norm_one, eps);
            let mut cpu_batch_logits = vec![0.0_f32; vocab];
            gemv_ggml_raw(GgmlQuantKind::F32, vocab, hidden, &lm_f32, &f_final, &mut cpu_batch_logits)?;
            let mut cpu_batch_arg = 0_u32;
            for (i, &val) in cpu_batch_logits.iter().enumerate() {
                if val > cpu_batch_logits[cpu_batch_arg as usize] {
                    cpu_batch_arg = i as u32;
                }
            }
            assert_eq!(layer_dec_arg, cpu_batch_arg, "layer dec argmax mismatch on {kind:?}");
            assert_eq!(layer_pf_arg, cpu_batch_arg, "layer batch argmax mismatch on {kind:?}");
            let dec_err = layer_dec_logits
                .iter()
                .zip(&cpu_batch_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let pf_err = layer_pf_logits
                .iter()
                .zip(&cpu_batch_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                dec_err < 1e-3 && pf_err < 1e-3,
                "Metal GGML {kind:?} GEMM/GEMV mismatch: dec_err={dec_err}, pf_err={pf_err}"
            );
        }

        // Cross-check non-zero multi-format decode (g_gemv_ggml_4sg) vs batched prefill (g_gemm_ggml_batch)
        let nz_q = fill_ggml_tensor(GgmlQuantKind::Q4K, 256, hidden, 101)?;
        let nz_k = fill_ggml_tensor(GgmlQuantKind::Q40, 128, hidden, 102)?;
        let nz_v = fill_ggml_tensor(GgmlQuantKind::Q80, 128, hidden, 103)?;
        let nz_o = fill_ggml_tensor(GgmlQuantKind::Q6K, hidden, 256, 104)?;
        let nz_gate = fill_ggml_tensor(GgmlQuantKind::Mxfp4, inter, hidden, 105)?;
        let nz_up = fill_ggml_tensor(GgmlQuantKind::Iq4Nl, inter, hidden, 106)?;
        let nz_down = fill_ggml_tensor(GgmlQuantKind::Q4K, hidden, inter, 107)?;
        let nz_lm = fill_ggml_tensor(GgmlQuantKind::Q6K, vocab, hidden, 108)?;
        let nz_layer = MetalGraphLayerRef {
            input_norm: &norm_one,
            kind: MetalLayerKindRef::FullAttention {
                q: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &nz_q },
                q_b: None,
                k: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q40, weights: &nz_k },
                k_b: None,
                v: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q80, weights: &nz_v },
                v_b: None,
                o: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q6K, weights: &nz_o },
                o_b: None,
                q_norm: None,
                k_norm: None,
                sliding_window: 0,
                num_kv_heads: 2,
                head_dim: 64,
                partial_rotary_dim: None,
                rope_theta: 10000.0,
            },
            post_attn_norm: &norm_one,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: inter as u32,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Mxfp4, weights: &nz_gate }),
            up: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Iq4Nl, weights: &nz_up }),
            down: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Q4K, weights: &nz_down }),
            gemma4_moe: None,
            gemma4_ple: None,
        };
        let nz_graph = MetalCausalGraph::create(
            cfg,
            &embed,
            &norm_one,
            Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Q6K, weights: &nz_lm }),
            &[nz_layer],
        )?;
        let _ = nz_graph.forward_token(1, 0, None)?;
        let mut dec_logits = vec![0.0_f32; vocab];
        let dec_argmax = nz_graph.forward_token(tok as u32, 1, Some(&mut dec_logits))?;
        nz_graph.reset_kv(true);
        let mut batch_logits = vec![0.0_f32; vocab];
        let batch_argmax = nz_graph.prefill_tokens(&[1, tok as u32], 0, Some(&mut batch_logits))?;
        assert_eq!(dec_argmax, batch_argmax);
        let dec_vs_batch = dec_logits
            .iter()
            .zip(&batch_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(dec_vs_batch < 5e-2, "GGML decode vs batch mismatch={dec_vs_batch}");

        // Cross-check non-zero multi-format decode vs prefill across the newly added IQ/QK/TQ formats.
        let mut nz2_k = fill_ggml_tensor(GgmlQuantKind::Q41, 128, hidden, 302)?;
        for blk in nz2_k.as_chunks_mut::<20>().0 {
            // Set zero-centered m = -0.5_f16 (0xB800) so attention keys remain zero-mean.
            blk[2] = 0x00;
            blk[3] = 0xB8;
        }
        let nz2_q = fill_ggml_tensor(GgmlQuantKind::Q2K, 256, hidden, 301)?;
        let nz2_v = fill_ggml_tensor(GgmlQuantKind::Iq2Xxs, 128, hidden, 303)?;
        let nz2_o = fill_ggml_tensor(GgmlQuantKind::Iq3S, hidden, 256, 304)?;
        let nz2_gate = fill_ggml_tensor(GgmlQuantKind::Iq1M, inter, hidden, 305)?;
        let nz2_up = fill_ggml_tensor(GgmlQuantKind::Tq10, inter, hidden, 306)?;
        let nz2_down = fill_ggml_tensor(GgmlQuantKind::Tq20, hidden, inter, 307)?;
        let nz2_lm = fill_ggml_tensor(GgmlQuantKind::Iq1S, vocab, hidden, 308)?;
        let nz2_layer = MetalGraphLayerRef {
            input_norm: &norm_one,
            kind: MetalLayerKindRef::FullAttention {
                q: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q2K, weights: &nz2_q },
                q_b: None,
                k: MetalWeightRef::Ggml { kind: GgmlQuantKind::Q41, weights: &nz2_k },
                k_b: None,
                v: MetalWeightRef::Ggml { kind: GgmlQuantKind::Iq2Xxs, weights: &nz2_v },
                v_b: None,
                o: MetalWeightRef::Ggml { kind: GgmlQuantKind::Iq3S, weights: &nz2_o },
                o_b: None,
                q_norm: None,
                k_norm: None,
                sliding_window: 0,
                num_kv_heads: 2,
                head_dim: 64,
                partial_rotary_dim: None,
                rope_theta: 10000.0,
            },
            post_attn_norm: &norm_one,
            attn_post_norm: None,
            mlp_post_norm: None,
            layer_scalar: 1.0,
            inter_dim: inter as u32,
            kv_source_layer: -1,
            moe_has_dense_mlp: true,
            gate: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Iq1M, weights: &nz2_gate }),
            up: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Tq10, weights: &nz2_up }),
            down: Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Tq20, weights: &nz2_down }),
            gemma4_moe: None,
            gemma4_ple: None,
        };
        let nz2_graph = MetalCausalGraph::create(
            cfg,
            &embed,
            &norm_one,
            Some(MetalWeightRef::Ggml { kind: GgmlQuantKind::Iq1S, weights: &nz2_lm }),
            &[nz2_layer],
        )?;
        let _ = nz2_graph.forward_token(1, 0, None)?;
        let mut dec2_logits = vec![0.0_f32; vocab];
        let dec2_argmax = nz2_graph.forward_token(tok as u32, 1, Some(&mut dec2_logits))?;
        nz2_graph.reset_kv(true);
        let mut batch2_logits = vec![0.0_f32; vocab];
        let batch2_argmax = nz2_graph.prefill_tokens(&[1, tok as u32], 0, Some(&mut batch2_logits))?;
        assert_eq!(dec2_argmax, batch2_argmax);
        let dec2_vs_batch = dec2_logits
            .iter()
            .zip(&batch2_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(dec2_vs_batch < 5e-2, "GGML new-format decode vs batch mismatch={dec2_vs_batch}");
        Ok(())
    }

    #[test]
    fn cuda_driver_version_formatting_and_plugin_routing_plans_are_accurate() {
        assert_eq!(super::format_cuda_driver_version(13050), "13.5");
        assert_eq!(super::format_cuda_driver_version(12080), "12.8");
        assert_eq!(super::format_cuda_driver_version(11080), "11.8");
        for is_windows in [false, true] {
            let slots = super::cuda_slot_filenames_for_os(is_windows);
            let p13 = super::cuda_plugin_plan_for_driver_os(Some(13050), is_windows);
            assert!(p13.skipped.is_empty());
            assert_eq!(p13.compatible_candidates[..3], [slots.cuda13, slots.legacy, slots.cuda12]);
            let p12 = super::cuda_plugin_plan_for_driver_os(Some(12080), is_windows);
            assert_eq!(p12.compatible_candidates[..2], [slots.cuda12, slots.legacy]);
            assert_eq!(p12.skipped, vec![(slots.cuda13, "requires NVIDIA driver >= R580 (CUDA 13.0+), detected driver CUDA 12.8".to_owned())]);
            let p11 = super::cuda_plugin_plan_for_driver_os(Some(11080), is_windows);
            assert!(p11.compatible_candidates.is_empty());
            assert!(p11.skipped.iter().any(|(n, r)| *n == slots.cuda13 && r.contains("11.8") && r.contains("12.0")));
            let pnone = super::cuda_plugin_plan_for_driver_os(None, is_windows);
            assert!(pnone.compatible_candidates.is_empty());
            assert!(pnone.skipped.iter().all(|(_, r)| r.contains("nvcuda.dll / libcuda.so.1")));
        }
        assert!(super::cuda_plugin_plan_for_driver(Some(13050)).skipped.is_empty());
        assert_eq!(super::cuda_plugin_plan_for_driver(Some(12080)).skipped.len(), 1);
        assert!(super::cuda_plugin_plan_for_driver(Some(11080)).compatible_candidates.is_empty());
        assert!(super::cuda_plugin_plan_for_driver(None).compatible_candidates.is_empty());
    }

    #[test]
    fn local_hardware_probe_report_covers_all_backends_deterministically()
    -> Result<(), Box<dyn std::error::Error>> {
        let report = super::probe_local_hardware_availability(None);
        assert_eq!(report.abi_version, super::PRISM_HAL_ABI_VERSION);
        assert!(!report.cpu_simd_arch.is_empty());
        let ids: Vec<&str> = report.backends.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(ids, vec!["metal", "cuda13", "cuda12", "vulkan", "cpu"]);
        assert_eq!(report.backends.iter().filter(|b| b.selected).count(), 1);
        let selected = report.backends.iter().find(|b| b.selected).ok_or("missing selected backend")?;
        assert_eq!((&selected.id, selected.backend, selected.status), (&report.selected_id, report.selected_backend, super::BackendAvailabilityStatus::Available));
        let cpu = report.backends.iter().find(|b| b.id == "cpu").ok_or("missing cpu")?;
        assert!(cpu.memory_bytes.unwrap_or(0) > 0);
        assert_eq!(cpu.arch_tag.as_deref(), Some(report.cpu_simd_arch.as_str()));
        #[cfg(target_os = "macos")]
        {
            assert!(report.nvidia_driver_cuda_version.is_none() && report.nvidia_driver_cuda.is_none() && report.cublaslt_library.is_none());
            for id in ["cuda13", "cuda12"] {
                let b = report.backends.iter().find(|e| e.id == id).ok_or("missing cuda slot")?;
                assert_eq!(b.status, super::BackendAvailabilityStatus::NotApplicable);
            }
            let vk = report.backends.iter().find(|b| b.id == "vulkan").ok_or("missing vulkan")?;
            assert_eq!(vk.status, super::BackendAvailabilityStatus::Unavailable);
            assert!(vk.reason.as_deref().unwrap_or("").contains("MoltenVK is prohibited on macOS"));
            assert!(cpu.features.iter().any(|f| f == "Accelerate"));
        }
        let summary = report.format_compact_summary();
        assert!(summary.contains(&report.selected_id) && summary.contains(&report.cpu_simd_arch));
        Ok(())
    }
}
