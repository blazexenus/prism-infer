//! Unified local hardware availability probing across Metal, CUDA 13, CUDA 12, Vulkan, and CPU.

use std::path::{Path, PathBuf};

use prism_protocol::AccelBackend;

use crate::ffi::{
    LoadedHalVTable, PRISM_HAL_ABI_VERSION, cuda_slot_filenames_for_os, format_cuda_driver_version,
    probe_cublaslt_library, probe_nvidia_cuda_driver_version,
};
use crate::{cpu_simd_arch_tag, probe_vtable, probe_vulkan_plugin_caps};

/// Readiness classification for a single local backend slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendAvailabilityStatus {
    Available,
    Standby,
    Unavailable,
    NotBundled,
    NotApplicable,
}

impl BackendAvailabilityStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Standby => "standby",
            Self::Unavailable => "unavailable",
            Self::NotBundled => "not_bundled",
            Self::NotApplicable => "not_applicable",
        }
    }
}

/// Detailed probe result for one hardware backend slot (`metal`, `cuda13`, `cuda12`, `vulkan`, `cpu`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalBackendAvailability {
    pub id: String,
    pub display_name: String,
    pub backend: AccelBackend,
    pub status: BackendAvailabilityStatus,
    pub selected: bool,
    pub source: String,
    pub device_name: Option<String>,
    pub arch_tag: Option<String>,
    pub memory_bytes: Option<u64>,
    pub features: Vec<String>,
    pub reason: Option<String>,
}

/// Complete local host hardware probe report in `AccelBackend::Auto` priority order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalHardwareProbeReport {
    pub os: String,
    pub arch: String,
    pub abi_version: u32,
    pub plugin_dir: Option<PathBuf>,
    pub nvidia_driver_cuda_version: Option<i32>,
    pub nvidia_driver_cuda: Option<String>,
    pub cublaslt_library: Option<String>,
    pub cpu_simd_arch: String,
    pub selected_backend: AccelBackend,
    pub selected_id: String,
    pub backends: Vec<LocalBackendAvailability>,
}

impl LocalHardwareProbeReport {
    /// Formats a concise single-line summary suitable for startup logging.
    #[must_use]
    pub fn format_compact_summary(&self) -> String {
        let driver = self.nvidia_driver_cuda.as_deref().unwrap_or("none");
        let cublas = self.cublaslt_library.as_deref().unwrap_or("none");
        let entries: Vec<String> = self
            .backends
            .iter()
            .map(|entry| {
                let marker = if entry.selected { "*" } else { "" };
                let detail = entry
                    .device_name
                    .as_deref()
                    .or(entry.reason.as_deref())
                    .unwrap_or("-");
                format!("{marker}{}={}({detail})", entry.id, entry.status.as_str())
            })
            .collect();
        format!(
            "hal[{}/{} abi={} selected={} driver_cuda={} cublaslt={} simd={}]: {}",
            self.os,
            self.arch,
            self.abi_version,
            self.selected_id,
            driver,
            cublas,
            self.cpu_simd_arch,
            entries.join(" | ")
        )
    }
}

/// Probes all local compute backends (`metal`, `cuda13`, `cuda12`, `vulkan`, `cpu`) in deterministic
/// `AccelBackend::Auto` priority order without faking readiness for unbundled or incompatible slots.
#[must_use]
pub fn probe_local_hardware_availability(plugin_dir: Option<&Path>) -> LocalHardwareProbeReport {
    let resolved_plugin_dir = plugin_dir.map(Path::to_path_buf).or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
    });
    let nvidia_driver_cuda_version = probe_nvidia_cuda_driver_version();
    let nvidia_driver_cuda = nvidia_driver_cuda_version.map(format_cuda_driver_version);
    let cublaslt_library =
        probe_cublaslt_library(nvidia_driver_cuda_version).map(str::to_owned);
    let cpu_simd_arch = cpu_simd_arch_tag().to_owned();

    let mut backends = vec![
        probe_metal_slot(),
        probe_cuda13_slot(
            resolved_plugin_dir.as_deref(),
            nvidia_driver_cuda_version,
            cublaslt_library.as_deref(),
        ),
        probe_cuda12_slot(
            resolved_plugin_dir.as_deref(),
            nvidia_driver_cuda_version,
            cublaslt_library.as_deref(),
        ),
        probe_vulkan_slot(resolved_plugin_dir.as_deref()),
        probe_cpu_slot(&cpu_simd_arch),
    ];

    let (selected_backend, selected_id) = select_primary_backend(&mut backends);

    LocalHardwareProbeReport {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        abi_version: PRISM_HAL_ABI_VERSION,
        plugin_dir: resolved_plugin_dir,
        nvidia_driver_cuda_version,
        nvidia_driver_cuda,
        cublaslt_library,
        cpu_simd_arch,
        selected_backend,
        selected_id,
        backends,
    }
}

fn select_primary_backend(backends: &mut [LocalBackendAvailability]) -> (AccelBackend, String) {
    if let Some(entry) = backends
        .iter_mut()
        .find(|b| b.status == BackendAvailabilityStatus::Standby)
    {
        entry.selected = true;
        entry.status = BackendAvailabilityStatus::Available;
        return (entry.backend, entry.id.clone());
    }
    if let Some(cpu) = backends.iter_mut().find(|b| b.id == "cpu") {
        cpu.selected = true;
        return (cpu.backend, cpu.id.clone());
    }
    (AccelBackend::Cpu, "cpu".to_owned())
}

fn probe_metal_slot() -> LocalBackendAvailability {
    if !cfg!(target_os = "macos") {
        return LocalBackendAvailability {
            id: "metal".to_owned(),
            display_name: "Metal".to_owned(),
            backend: AccelBackend::Metal,
            status: BackendAvailabilityStatus::NotApplicable,
            selected: false,
            source: "builtin".to_owned(),
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: Some("macOS Apple Silicon only".to_owned()),
        };
    }
    let Some(vt) = LoadedHalVTable::metal() else {
        return LocalBackendAvailability {
            id: "metal".to_owned(),
            display_name: "Metal".to_owned(),
            backend: AccelBackend::Metal,
            status: BackendAvailabilityStatus::Unavailable,
            selected: false,
            source: "builtin".to_owned(),
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: Some("built-in Metal vtable unavailable on host".to_owned()),
        };
    };
    match probe_vtable(&vt) {
        Ok((info, _)) => {
            let tensor_feature = if info.supports_metal4_tensor_ops {
                "Metal 4 TensorOps"
            } else {
                "Metal 3 simdgroup"
            };
            LocalBackendAvailability {
                id: "metal".to_owned(),
                display_name: "Metal".to_owned(),
                backend: AccelBackend::Metal,
                status: BackendAvailabilityStatus::Standby,
                selected: false,
                source: "builtin".to_owned(),
                device_name: Some(info.device_name),
                arch_tag: Some(info.arch_tag),
                memory_bytes: Some(info.total_memory_bytes),
                features: vec![tensor_feature.to_owned(), "UMA".to_owned()],
                reason: None,
            }
        }
        Err(err) => LocalBackendAvailability {
            id: "metal".to_owned(),
            display_name: "Metal".to_owned(),
            backend: AccelBackend::Metal,
            status: BackendAvailabilityStatus::Unavailable,
            selected: false,
            source: "builtin".to_owned(),
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: Some(err.to_string()),
        },
    }
}

struct CudaSlotSpec<'a> {
    id: &'a str,
    display_name: &'a str,
    filenames: &'a [&'static str],
    min_driver_version: i32,
}

fn probe_cuda13_slot(
    plugin_dir: Option<&Path>,
    driver_version: Option<i32>,
    cublaslt_library: Option<&str>,
) -> LocalBackendAvailability {
    let slots = cuda_slot_filenames_for_os(cfg!(target_os = "windows"));
    probe_cuda_slot(
        &CudaSlotSpec {
            id: "cuda13",
            display_name: "CUDA 13",
            filenames: &[slots.cuda13],
            min_driver_version: 13000,
        },
        plugin_dir,
        driver_version,
        cublaslt_library,
    )
}

fn probe_cuda12_slot(
    plugin_dir: Option<&Path>,
    driver_version: Option<i32>,
    cublaslt_library: Option<&str>,
) -> LocalBackendAvailability {
    let slots = cuda_slot_filenames_for_os(cfg!(target_os = "windows"));
    let mut candidates = vec![slots.cuda12, slots.legacy];
    if let Some(alias) = slots.windows_lib_alias {
        candidates.push(alias);
    }
    probe_cuda_slot(
        &CudaSlotSpec {
            id: "cuda12",
            display_name: "CUDA 12",
            filenames: &candidates,
            min_driver_version: 12000,
        },
        plugin_dir,
        driver_version,
        cublaslt_library,
    )
}

fn probe_cuda_slot(
    spec: &CudaSlotSpec<'_>,
    plugin_dir: Option<&Path>,
    driver_version: Option<i32>,
    cublaslt_library: Option<&str>,
) -> LocalBackendAvailability {
    let id = spec.id;
    let display_name = spec.display_name;
    let filenames = spec.filenames;
    let min_driver_version = spec.min_driver_version;
    if cfg!(target_os = "macos") {
        return LocalBackendAvailability {
            id: id.to_owned(),
            display_name: display_name.to_owned(),
            backend: AccelBackend::Cuda,
            status: BackendAvailabilityStatus::NotApplicable,
            selected: false,
            source: "plugin".to_owned(),
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: Some("NVIDIA CUDA is not supported on macOS".to_owned()),
        };
    }

    let found_path = plugin_dir.and_then(|dir| {
        filenames
            .iter()
            .map(|name| (name, dir.join(name)))
            .find(|(_, p)| p.is_file())
    });

    let Some((matched_name, path)) = found_path else {
        let dir_label = plugin_dir
            .map(|d| d.display().to_string())
            .unwrap_or_else(|| "<none>".to_owned());
        return LocalBackendAvailability {
            id: id.to_owned(),
            display_name: display_name.to_owned(),
            backend: AccelBackend::Cuda,
            status: BackendAvailabilityStatus::NotBundled,
            selected: false,
            source: "plugin".to_owned(),
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: Some(format!(
                "plugin not bundled in {dir_label} (checked {})",
                filenames.join(", ")
            )),
        };
    };

    let source = format!("plugin:{matched_name}");
    match driver_version {
        None => {
            return LocalBackendAvailability {
                id: id.to_owned(),
                display_name: display_name.to_owned(),
                backend: AccelBackend::Cuda,
                status: BackendAvailabilityStatus::Unavailable,
                selected: false,
                source,
                device_name: None,
                arch_tag: None,
                memory_bytes: None,
                features: Vec::new(),
                reason: Some(
                    "no NVIDIA CUDA driver (nvcuda.dll / libcuda.so.1) detected on host".to_owned(),
                ),
            };
        }
        Some(v) if v < min_driver_version => {
            let reason = if min_driver_version >= 13000 {
                format!(
                    "requires NVIDIA driver >= R580 (CUDA 13.0+), detected driver CUDA {}",
                    format_cuda_driver_version(v)
                )
            } else {
                format!(
                    "detected NVIDIA driver CUDA {} is below minimum CUDA 12.0 baseline (Linux >= 525.60 / Windows >= 527.41)",
                    format_cuda_driver_version(v)
                )
            };
            return LocalBackendAvailability {
                id: id.to_owned(),
                display_name: display_name.to_owned(),
                backend: AccelBackend::Cuda,
                status: BackendAvailabilityStatus::Unavailable,
                selected: false,
                source,
                device_name: None,
                arch_tag: None,
                memory_bytes: None,
                features: Vec::new(),
                reason: Some(reason),
            };
        }
        Some(_) => {}
    }

    match LoadedHalVTable::load_plugin_file_checked(&path, AccelBackend::Cuda)
        .and_then(|loaded| probe_vtable(&loaded).map_err(|err| err.to_string()))
    {
        Ok((info, _)) => {
            let mut features = Vec::new();
            if info.supports_hw_fp8 {
                features.push("FP8".to_owned());
            }
            if info.supports_hw_nvfp4 {
                features.push("NVFP4".to_owned());
            }
            if cublaslt_library.is_some() {
                features.push("cuBLASLt".to_owned());
            }
            LocalBackendAvailability {
                id: id.to_owned(),
                display_name: display_name.to_owned(),
                backend: AccelBackend::Cuda,
                status: BackendAvailabilityStatus::Standby,
                selected: false,
                source,
                device_name: Some(info.device_name),
                arch_tag: Some(info.arch_tag),
                memory_bytes: Some(info.total_memory_bytes),
                features,
                reason: None,
            }
        }
        Err(err) => LocalBackendAvailability {
            id: id.to_owned(),
            display_name: display_name.to_owned(),
            backend: AccelBackend::Cuda,
            status: BackendAvailabilityStatus::Unavailable,
            selected: false,
            source,
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: Some(err),
        },
    }
}

fn probe_vulkan_slot(plugin_dir: Option<&Path>) -> LocalBackendAvailability {
    if cfg!(target_os = "macos") {
        return LocalBackendAvailability {
            id: "vulkan".to_owned(),
            display_name: "Vulkan".to_owned(),
            backend: AccelBackend::Vulkan,
            status: BackendAvailabilityStatus::Unavailable,
            selected: false,
            source: "plugin".to_owned(),
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: Some("MoltenVK is prohibited on macOS; use native Metal UMA".to_owned()),
        };
    }

    let filenames = LoadedHalVTable::plugin_candidate_filenames(AccelBackend::Vulkan);
    let found = plugin_dir.and_then(|dir| {
        filenames
            .iter()
            .find(|name| dir.join(name).is_file())
            .map(|name| (dir, *name))
    });
    let Some((dir, matched_name)) = found else {
        let dir_label = plugin_dir
            .map(|d| d.display().to_string())
            .unwrap_or_else(|| "<none>".to_owned());
        return LocalBackendAvailability {
            id: "vulkan".to_owned(),
            display_name: "Vulkan".to_owned(),
            backend: AccelBackend::Vulkan,
            status: BackendAvailabilityStatus::NotBundled,
            selected: false,
            source: "plugin".to_owned(),
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: Some(format!(
                "plugin not bundled in {dir_label} (checked {})",
                filenames.join(", ")
            )),
        };
    };

    let source = format!("plugin:{matched_name}");
    let probe = probe_vulkan_plugin_caps(&[dir]);
    if probe.is_usable() {
        let mut features = Vec::new();
        if probe.caps.supports_bda_64bit {
            features.push("BDA64".to_owned());
        }
        if probe.caps.supports_cooperative_matrix {
            features.push("CoopMat".to_owned());
        }
        if probe.caps.supports_integer_dot_product {
            features.push("IntDot".to_owned());
        }
        LocalBackendAvailability {
            id: "vulkan".to_owned(),
            display_name: "Vulkan".to_owned(),
            backend: AccelBackend::Vulkan,
            status: BackendAvailabilityStatus::Standby,
            selected: false,
            source,
            device_name: Some(probe.caps.device_name),
            arch_tag: Some(probe.caps.arch_tag),
            memory_bytes: Some(probe.caps.total_memory_bytes),
            features,
            reason: None,
        }
    } else {
        LocalBackendAvailability {
            id: "vulkan".to_owned(),
            display_name: "Vulkan".to_owned(),
            backend: AccelBackend::Vulkan,
            status: BackendAvailabilityStatus::Unavailable,
            selected: false,
            source,
            device_name: None,
            arch_tag: None,
            memory_bytes: None,
            features: Vec::new(),
            reason: probe
                .diagnostic
                .or_else(|| Some("Vulkan ICD unavailable or probe failed".to_owned())),
        }
    }
}

fn probe_cpu_slot(cpu_simd_arch: &str) -> LocalBackendAvailability {
    let cpu_vt = LoadedHalVTable::cpu();
    match probe_vtable(&cpu_vt) {
        Ok((info, _)) => {
            let tier = if cfg!(target_os = "macos") {
                "Accelerate"
            } else if cpu_simd_arch.contains("avx512") {
                "AVX-512"
            } else if cpu_simd_arch.contains("avx2") {
                "AVX2"
            } else if cpu_simd_arch.contains("neon") {
                "NEON"
            } else {
                "Scalar"
            };
            LocalBackendAvailability {
                id: "cpu".to_owned(),
                display_name: "CPU".to_owned(),
                backend: AccelBackend::Cpu,
                status: BackendAvailabilityStatus::Standby,
                selected: false,
                source: "builtin".to_owned(),
                device_name: Some(info.device_name),
                arch_tag: Some(cpu_simd_arch.to_owned()),
                memory_bytes: Some(info.total_memory_bytes),
                features: vec![cpu_simd_arch.to_owned(), tier.to_owned()],
                reason: None,
            }
        }
        Err(err) => LocalBackendAvailability {
            id: "cpu".to_owned(),
            display_name: "CPU".to_owned(),
            backend: AccelBackend::Cpu,
            status: BackendAvailabilityStatus::Unavailable,
            selected: false,
            source: "builtin".to_owned(),
            device_name: None,
            arch_tag: Some(cpu_simd_arch.to_owned()),
            memory_bytes: None,
            features: vec![cpu_simd_arch.to_owned()],
            reason: Some(err.to_string()),
        },
    }
}
