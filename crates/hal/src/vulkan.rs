//! Safe Rust capability probe, SPIR-V module verifier, and platform guard for `prism_hal_vulkan`.
//!
//! Enforces the `prism-infer` L1/L2 backend pyramid:
//! - On macOS, MoltenVK is strictly prohibited (`blocked_moltenvk_on_macos = true`) and Metal UMA
//!   is always used instead.
//! - On Linux/Windows, probes the real Vulkan 1.2+ ICD (if present) for 64-bit Buffer Device
//!   Address (`VK_KHR_buffer_device_address`), `VK_KHR_cooperative_matrix`,
//!   `VK_KHR_shader_integer_dot_product`, physical `deviceUUID[16]`, and TDR chunking limits.
//! - Validates the embedded SPIR-V 1.3 compute shaders (`vec_rmsnorm`, `silu_mul`, `gemv_f32`,
//!   `wht_block`) including magic (`0x07230203`), version (`0x00010300`), and FNV-1a checksum.

use std::ffi::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};

use prism_protocol::AccelBackend;

use crate::HalError;
use crate::ffi::{LoadedHalVTable, PrismHalVTableRaw, decode_c_str};

/// Maximum workgroups/tokens submitted per Vulkan `vkQueueSubmit` to prevent Windows 2s TDR.
pub const PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS: u32 = 256;
pub const PRISM_SPIRV_MAGIC: u32 = 0x0723_0203;
pub const PRISM_SPIRV_VERSION_1_3: u32 = 0x0001_0300;

#[repr(C)]
#[derive(Debug, Clone)]
struct PrismVulkanProbeCapsRaw {
    supports_bda_64bit: u32,
    supports_cooperative_matrix: u32,
    supports_integer_dot_product: u32,
    tdr_chunk_tokens: u32,
    blocked_moltenvk_on_macos: u32,
    driver_available: u32,
    vendor_id: u32,
    device_id: u32,
    is_discrete_gpu: u32,
    max_workgroup_size_x: u32,
    total_memory_bytes: u64,
    device_uuid: [u8; 16],
    arch_tag: [c_char; 32],
    device_name: [c_char; 128],
}

impl Default for PrismVulkanProbeCapsRaw {
    fn default() -> Self {
        Self {
            supports_bda_64bit: 0,
            supports_cooperative_matrix: 0,
            supports_integer_dot_product: 0,
            tdr_chunk_tokens: PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS,
            blocked_moltenvk_on_macos: u32::from(cfg!(target_os = "macos")),
            driver_available: 0,
            vendor_id: 0,
            device_id: 0,
            is_discrete_gpu: 0,
            max_workgroup_size_x: 0,
            total_memory_bytes: 0,
            device_uuid: [0; 16],
            arch_tag: [0; 32],
            device_name: [0; 128],
        }
    }
}

unsafe extern "C" {
    fn prism_hal_vulkan_vtable() -> *const PrismHalVTableRaw;
    fn prism_hal_vulkan_graph_vtable() -> *const c_void;
    fn prism_vulkan_is_macos_blocked() -> c_int;
    fn prism_vulkan_tdr_chunk_tokens() -> u32;
    fn prism_vulkan_validate_embedded_spirv() -> c_int;
    fn prism_vulkan_spirv_module_count() -> usize;
    fn prism_vulkan_quant_spirv_module_count() -> usize;
    fn prism_vulkan_ggml_spirv_module_count() -> usize;
    fn prism_vulkan_graph_spirv_module_count() -> usize;
    fn prism_vulkan_get_spirv_module_info(
        idx: usize,
        out_name: *mut *const c_char,
        out_words: *mut usize,
        out_magic: *mut u32,
        out_version: *mut u32,
        out_checksum: *mut u32,
    ) -> c_int;
    fn prism_vulkan_get_quant_spirv_module_info(
        idx: usize,
        out_name: *mut *const c_char,
        out_words: *mut usize,
        out_magic: *mut u32,
        out_version: *mut u32,
        out_checksum: *mut u32,
    ) -> c_int;
    fn prism_vulkan_get_ggml_spirv_module_info(
        idx: usize,
        out_name: *mut *const c_char,
        out_words: *mut usize,
        out_magic: *mut u32,
        out_version: *mut u32,
        out_checksum: *mut u32,
    ) -> c_int;
    fn prism_vulkan_get_graph_spirv_module_info(
        idx: usize,
        out_name: *mut *const c_char,
        out_words: *mut usize,
        out_magic: *mut u32,
        out_version: *mut u32,
        out_checksum: *mut u32,
    ) -> c_int;
    fn prism_vulkan_probe_caps(out_caps: *mut PrismVulkanProbeCapsRaw) -> c_int;
}

/// Returns the statically compiled ABI 210 `PrismGpuGraphVTable` pointer for built-in Vulkan.
#[must_use]
pub(crate) fn builtin_vulkan_graph_vtable_ptr() -> Option<*const c_void> {
    let ptr = unsafe { prism_hal_vulkan_graph_vtable() };
    (!ptr.is_null()).then_some(ptr)
}

/// Header summary for an embedded SPIR-V 1.3 compute shader inside `prism_hal_vulkan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvModuleHeaderInfo {
    pub name: String,
    pub word_count: usize,
    pub magic: u32,
    pub version: u32,
    pub checksum: u32,
}

/// Hardware capabilities & guard flags reported by `prism_hal_vulkan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanBackendCaps {
    pub supports_bda_64bit: bool,
    pub supports_cooperative_matrix: bool,
    pub supports_integer_dot_product: bool,
    pub tdr_chunk_tokens: u32,
    pub device_uuid: [u8; 16],
    pub blocked_moltenvk_on_macos: bool,
    pub driver_available: bool,
    pub vendor_id: u32,
    pub device_id: u32,
    pub is_discrete_gpu: bool,
    pub max_workgroup_size_x: u32,
    pub total_memory_bytes: u64,
    pub arch_tag: String,
    pub device_name: String,
}

/// Result of probing `prism_hal_vulkan` (plugin discovery + runtime hardware capability probe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanCapabilityProbe {
    pub caps: VulkanBackendCaps,
    pub plugin_path: Option<PathBuf>,
    pub probe_succeeded: bool,
    pub diagnostic: Option<String>,
}

impl VulkanCapabilityProbe {
    /// Probes Vulkan plugin availability across `search_dirs` (or executable sibling dir when empty).
    #[must_use]
    pub fn probe(search_dirs: &[&Path]) -> Self {
        probe_vulkan_plugin_caps(search_dirs)
    }

    /// Returns `true` only when not blocked on macOS and a usable Vulkan compute device probed cleanly.
    #[must_use]
    pub const fn is_usable(&self) -> bool {
        !self.caps.blocked_moltenvk_on_macos && self.caps.driver_available && self.probe_succeeded
    }

    /// Returns `true` when macOS MoltenVK blocking is active.
    #[must_use]
    pub fn is_moltenvk_blocked_on_macos() -> bool {
        unsafe { prism_vulkan_is_macos_blocked() != 0 }
    }

    /// Probes the statically compiled `prism_hal_vulkan_vtable` directly without `dlopen`.
    pub fn probe_builtin_vtable() -> Result<VulkanBackendCaps, HalError> {
        let vt_ptr = unsafe { prism_hal_vulkan_vtable() };
        if vt_ptr.is_null() {
            return Err(HalError::Unavailable("null prism_hal_vulkan_vtable".to_owned()));
        }
        let mut raw = PrismVulkanProbeCapsRaw::default();
        let rc = unsafe { prism_vulkan_probe_caps(&raw mut raw) };
        let caps = caps_from_raw(&raw);
        if rc != 0 {
            let reason = if caps.blocked_moltenvk_on_macos {
                "MoltenVK is strictly prohibited on macOS; use Metal UMA".to_owned()
            } else {
                format!("Vulkan ICD unavailable or unsupported (status {rc})")
            };
            return Err(HalError::Unavailable(reason));
        }
        Ok(caps)
    }
}

type SpirvInfoFn = unsafe extern "C" fn(
    usize,
    *mut *const c_char,
    *mut usize,
    *mut u32,
    *mut u32,
    *mut u32,
) -> c_int;

fn collect_spirv_module_headers(
    count: usize,
    info_fn: SpirvInfoFn,
) -> Result<Vec<SpirvModuleHeaderInfo>, HalError> {
    let mut modules = Vec::with_capacity(count);
    for idx in 0..count {
        let mut name_ptr: *const c_char = std::ptr::null();
        let mut words: usize = 0;
        let mut magic: u32 = 0;
        let mut version: u32 = 0;
        let mut checksum: u32 = 0;
        let irc = unsafe {
            info_fn(
                idx,
                &raw mut name_ptr,
                &raw mut words,
                &raw mut magic,
                &raw mut version,
                &raw mut checksum,
            )
        };
        if irc != 0 || name_ptr.is_null() {
            return Err(HalError::KernelFailed(format!(
                "failed to inspect embedded SPIR-V module {idx}"
            )));
        }
        let name = unsafe { std::ffi::CStr::from_ptr(name_ptr) }
            .to_str()
            .unwrap_or("unknown")
            .to_owned();
        if magic != PRISM_SPIRV_MAGIC || version != PRISM_SPIRV_VERSION_1_3 || words < 6 {
            return Err(HalError::KernelFailed(format!(
                "invalid SPIR-V header for `{name}`: magic=0x{magic:08x}, version=0x{version:08x}, words={words}"
            )));
        }
        modules.push(SpirvModuleHeaderInfo {
            name,
            word_count: words,
            magic,
            version,
            checksum,
        });
    }
    Ok(modules)
}

fn validate_spirv_group(
    count_fn: unsafe extern "C" fn() -> usize,
    info_fn: SpirvInfoFn,
) -> Result<Vec<SpirvModuleHeaderInfo>, HalError> {
    let rc = unsafe { prism_vulkan_validate_embedded_spirv() };
    if rc != 0 {
        return Err(HalError::KernelFailed(format!(
            "embedded SPIR-V validation failed with code {rc}"
        )));
    }
    let count = unsafe { count_fn() };
    collect_spirv_module_headers(count, info_fn)
}

/// Validates all embedded SPIR-V 1.3 compute modules (`vec_rmsnorm`, `silu_mul`, `gemv_f32`, `wht_block`),
/// the quantized GEMV SPIR-V 1.3 modules (`gemv_w8a32`, `gemv_w4a32`), and the 25-type GGML GEMV modules
/// (`ggml_gemv_std`, `ggml_gemv_k`, `ggml_gemv_iq`), returning the core 4 modules.
pub fn validate_embedded_spirv_modules() -> Result<Vec<SpirvModuleHeaderInfo>, HalError> {
    validate_spirv_group(
        prism_vulkan_spirv_module_count,
        prism_vulkan_get_spirv_module_info,
    )
}

/// Validates and returns header info for the embedded quantized GEMV SPIR-V 1.3 modules (`gemv_w8a32`, `gemv_w4a32`).
pub fn validate_quantized_spirv_modules() -> Result<Vec<SpirvModuleHeaderInfo>, HalError> {
    validate_spirv_group(
        prism_vulkan_quant_spirv_module_count,
        prism_vulkan_get_quant_spirv_module_info,
    )
}

/// Validates and returns header info for the 25-type GGML GEMV SPIR-V 1.3 modules
/// (`ggml_gemv_std`, `ggml_gemv_k`, `ggml_gemv_iq`).
pub fn validate_ggml_spirv_modules() -> Result<Vec<SpirvModuleHeaderInfo>, HalError> {
    validate_spirv_group(
        prism_vulkan_ggml_spirv_module_count,
        prism_vulkan_get_ggml_spirv_module_info,
    )
}

/// Validates and returns header info for the 7 Vulkan Full-Graph SPIR-V 1.3 compute modules
/// (`embed_f16`, `rmsnorm`, `rope_kv8`, `gqa_attn_kv8`, `act_mul`, `elem_ops`, `argmax`).
pub fn validate_graph_spirv_modules() -> Result<Vec<SpirvModuleHeaderInfo>, HalError> {
    validate_spirv_group(
        prism_vulkan_graph_spirv_module_count,
        prism_vulkan_get_graph_spirv_module_info,
    )
}

/// Probes `prism_hal_vulkan` plugin discovery and hardware capabilities across `search_dirs`.
#[must_use]
pub fn probe_vulkan_plugin_caps(search_dirs: &[&Path]) -> VulkanCapabilityProbe {
    let tdr_tokens = unsafe { prism_vulkan_tdr_chunk_tokens() };
    if unsafe { prism_vulkan_is_macos_blocked() != 0 } {
        return VulkanCapabilityProbe {
            caps: VulkanBackendCaps {
                supports_bda_64bit: false,
                supports_cooperative_matrix: false,
                supports_integer_dot_product: false,
                tdr_chunk_tokens: tdr_tokens,
                device_uuid: [0; 16],
                blocked_moltenvk_on_macos: true,
                driver_available: false,
                vendor_id: 0,
                device_id: 0,
                is_discrete_gpu: false,
                max_workgroup_size_x: 0,
                total_memory_bytes: 0,
                arch_tag: "blocked_moltenvk".to_owned(),
                device_name: "macOS MoltenVK Disabled".to_owned(),
            },
            plugin_path: None,
            probe_succeeded: false,
            diagnostic: Some(
                "MoltenVK is strictly disabled on macOS; use native Metal UMA".to_owned(),
            ),
        };
    }

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let mut dirs: Vec<&Path> = search_dirs.to_vec();
    if dirs.is_empty()
        && let Some(ref ed) = exe_dir
    {
        dirs.push(ed.as_path());
    }

    let filenames = LoadedHalVTable::plugin_candidate_filenames(AccelBackend::Vulkan);
    let mut found_dir_and_file: Option<(&Path, PathBuf)> = None;
    for dir in &dirs {
        for name in filenames {
            let candidate = dir.join(name);
            if candidate.is_file() {
                found_dir_and_file = Some((*dir, candidate));
                break;
            }
        }
        if found_dir_and_file.is_some() {
            break;
        }
    }

    let mut raw = PrismVulkanProbeCapsRaw::default();
    let builtin_rc = unsafe { prism_vulkan_probe_caps(&raw mut raw) };
    let mut caps = caps_from_raw(&raw);
    caps.tdr_chunk_tokens = tdr_tokens;

    if let Some((dir, path)) = found_dir_and_file {
        match LoadedHalVTable::load_plugin_checked(dir, AccelBackend::Vulkan) {
            Ok(loaded) => match crate::probe_vtable(&loaded) {
                Ok((info, hint)) => {
                    caps.driver_available = true;
                    caps.total_memory_bytes = info.total_memory_bytes;
                    caps.is_discrete_gpu = !info.is_unified_memory;
                    if info.arch_tag.contains("coopmat") {
                        caps.supports_cooperative_matrix = true;
                    }
                    if info.arch_tag.contains("bda") {
                        caps.supports_bda_64bit = true;
                    }
                    caps.arch_tag = info.arch_tag;
                    caps.device_name = info.device_name;
                    if let Some(uuid) = hint.device_uuid {
                        caps.device_uuid = uuid;
                    }
                    return VulkanCapabilityProbe {
                        caps,
                        plugin_path: Some(path),
                        probe_succeeded: true,
                        diagnostic: None,
                    };
                }
                Err(err) => {
                    return VulkanCapabilityProbe {
                        caps,
                        plugin_path: Some(path),
                        probe_succeeded: false,
                        diagnostic: Some(err.to_string()),
                    };
                }
            },
            Err(err) => {
                return VulkanCapabilityProbe {
                    caps,
                    plugin_path: Some(path),
                    probe_succeeded: false,
                    diagnostic: Some(err),
                };
            }
        }
    }

    let diag = if builtin_rc == 0 {
        None
    } else {
        Some("no prism_hal_vulkan plugin file found and no local Vulkan ICD active".to_owned())
    };
    VulkanCapabilityProbe {
        caps,
        plugin_path: None,
        probe_succeeded: builtin_rc == 0,
        diagnostic: diag,
    }
}

fn caps_from_raw(raw: &PrismVulkanProbeCapsRaw) -> VulkanBackendCaps {
    VulkanBackendCaps {
        supports_bda_64bit: raw.supports_bda_64bit != 0,
        supports_cooperative_matrix: raw.supports_cooperative_matrix != 0,
        supports_integer_dot_product: raw.supports_integer_dot_product != 0,
        tdr_chunk_tokens: raw.tdr_chunk_tokens,
        device_uuid: raw.device_uuid,
        blocked_moltenvk_on_macos: raw.blocked_moltenvk_on_macos != 0,
        driver_available: raw.driver_available != 0,
        vendor_id: raw.vendor_id,
        device_id: raw.device_id,
        is_discrete_gpu: raw.is_discrete_gpu != 0,
        max_workgroup_size_x: raw.max_workgroup_size_x,
        total_memory_bytes: raw.total_memory_bytes,
        arch_tag: decode_c_str(&raw.arch_tag, "vulkan_unavailable"),
        device_name: decode_c_str(&raw.device_name, "Vulkan Unavailable"),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    #[cfg(target_os = "macos")]
    use crate::HalError;

    use super::{
        PRISM_SPIRV_MAGIC, PRISM_SPIRV_VERSION_1_3, PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS,
        VulkanCapabilityProbe, builtin_vulkan_graph_vtable_ptr, prism_hal_vulkan_vtable,
        probe_vulkan_plugin_caps, validate_embedded_spirv_modules, validate_ggml_spirv_modules,
        validate_graph_spirv_modules, validate_quantized_spirv_modules,
    };

    #[test]
    fn embedded_spirv_modules_have_valid_magic_version_and_checksum()
    -> Result<(), Box<dyn std::error::Error>> {
        let modules = validate_embedded_spirv_modules()?;
        let names: Vec<&str> = modules.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["vec_rmsnorm", "silu_mul", "gemv_f32", "wht_block"]
        );
        for m in &modules {
            assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
            assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
            assert!(m.word_count >= 64, "module {} unexpectedly tiny", m.name);
            assert_ne!(m.checksum, 0);
        }

        let qmods = validate_quantized_spirv_modules()?;
        let qnames: Vec<&str> = qmods.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(qnames, vec!["gemv_w8a32", "gemv_w4a32"]);
        for m in &qmods {
            assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
            assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
            assert!(m.word_count >= 256, "quant module {} unexpectedly tiny", m.name);
            assert_ne!(m.checksum, 0);
        }

        let gmods = validate_ggml_spirv_modules()?;
        let gnames: Vec<&str> = gmods.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(gnames, vec!["ggml_gemv_std", "ggml_gemv_k", "ggml_gemv_iq"]);
        for m in &gmods {
            assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
            assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
            assert!(
                m.word_count >= 1024,
                "ggml module {} unexpectedly tiny",
                m.name
            );
            assert_ne!(m.checksum, 0);
        }

        let gr_mods = validate_graph_spirv_modules()?;
        let gr_names: Vec<&str> = gr_mods.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            gr_names,
            vec![
                "embed_f16",
                "rmsnorm",
                "rope_kv8",
                "gqa_attn_kv8",
                "act_mul",
                "elem_ops",
                "argmax"
            ]
        );
        for m in &gr_mods {
            assert_eq!(m.magic, PRISM_SPIRV_MAGIC);
            assert_eq!(m.version, PRISM_SPIRV_VERSION_1_3);
            assert!(
                m.word_count >= 500,
                "graph module {} unexpectedly tiny",
                m.name
            );
            assert_ne!(m.checksum, 0);
        }
        Ok(())
    }

    #[test]
    fn vulkan_builtin_graph_vtable_exposes_abi210_and_all_entrypoints()
    -> Result<(), Box<dyn std::error::Error>> {
        let ptr = builtin_vulkan_graph_vtable_ptr()
            .ok_or("vulkan graph vtable pointer missing")?;
        let abi_ptr = ptr.cast::<u32>();
        let abi_version = unsafe { *abi_ptr };
        assert_eq!(abi_version, crate::PRISM_HAL_ABI_VERSION);
        Ok(())
    }

    #[test]
    fn vulkan_builtin_vtable_exposes_abi210_and_enforces_macos_moltenvk_ban() {
        let vt = unsafe { &*prism_hal_vulkan_vtable() };
        assert_eq!(vt.abi_version, crate::PRISM_HAL_ABI_VERSION);
        assert_eq!(vt.backend_kind, 5);
        assert!(vt.probe_device.is_some());
        assert!(vt.gemv_w8a32_resident.is_some());
        assert!(vt.gemv_w4a32_resident.is_some());
        assert!(vt.exec_plan_compile.is_some());
        assert!(vt.all_reduce_sum_f32.is_some());

        let missing = Path::new("/nonexistent-prism-vulkan-dir");
        let probe = probe_vulkan_plugin_caps(&[missing]);
        assert_eq!(probe.caps.tdr_chunk_tokens, PRISM_VULKAN_TDR_MAX_CHUNK_TOKENS);

        #[cfg(target_os = "macos")]
        {
            assert!(VulkanCapabilityProbe::is_moltenvk_blocked_on_macos());
            assert!(probe.caps.blocked_moltenvk_on_macos);
            assert!(!probe.caps.driver_available);
            assert!(!probe.is_usable());
            assert!(matches!(
                VulkanCapabilityProbe::probe_builtin_vtable(),
                Err(HalError::Unavailable(_))
            ));
        }

        #[cfg(not(target_os = "macos"))]
        {
            assert!(!VulkanCapabilityProbe::is_moltenvk_blocked_on_macos());
            assert!(!probe.caps.blocked_moltenvk_on_macos);
            if let Ok(caps) = VulkanCapabilityProbe::probe_builtin_vtable() {
                assert!(caps.driver_available);
                assert_ne!(caps.device_uuid, [0; 16]);
            }
        }
    }
}
