//! Zero-SDK NVIDIA CUDA driver & cuBLASLt probing and dual-slot (`cuda13`/`cuda12`) routing plan.

use std::ffi::c_int;

use libloading::Library;

/// Returns the OS-specific NVIDIA CUDA driver library load candidates (including WSL2 `/usr/lib/wsl/lib`).
pub const fn cuda_driver_library_candidates_for_os(is_windows: bool) -> &'static [&'static str] {
    if is_windows {
        &["nvcuda.dll"]
    } else {
        &["libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"]
    }
}

/// Returns the driver-preferred `cuBLASLt` shared library candidates for the target OS.
pub const fn cublaslt_library_candidates_for_os(
    driver_version: Option<i32>,
    is_windows: bool,
) -> &'static [&'static str] {
    let prefer_13 = matches!(driver_version, Some(v) if v >= 13000);
    if is_windows {
        if prefer_13 {
            &["cublasLt64_13.dll", "cublasLt64_12.dll"]
        } else {
            &["cublasLt64_12.dll", "cublasLt64_13.dll"]
        }
    } else if prefer_13 {
        &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]
    } else {
        &["libcublasLt.so.12", "libcublasLt.so.13", "libcublasLt.so"]
    }
}

/// Probes the host NVIDIA CUDA driver version (`cuDriverGetVersion`) without linking CUDA SDK.
///
/// Returns `Some(version)` (e.g. `13050` for CUDA 13.5) when `rc == 0 && version > 0`, or `None`
/// on macOS or when no NVIDIA driver is present.
pub fn probe_nvidia_cuda_driver_version() -> Option<i32> {
    if cfg!(target_os = "macos") {
        return None;
    }
    let candidates = cuda_driver_library_candidates_for_os(cfg!(target_os = "windows"));
    unsafe {
        let lib = candidates
            .iter()
            .find_map(|&name| Library::new(name).ok())?;
        let sym: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_int) -> c_int> =
            lib.get(b"cuDriverGetVersion\0").ok()?;
        let mut version: c_int = 0;
        let rc = sym(&raw mut version);
        (rc == 0 && version > 0).then_some(version)
    }
}

/// Formats a raw CUDA driver version integer (e.g. `13050` -> `"13.5"`).
pub fn format_cuda_driver_version(version: i32) -> String {
    let clamped = version.max(0);
    let major = clamped / 1000;
    let minor = (clamped % 1000) / 10;
    format!("{major}.{minor}")
}

/// Probes a dynamically loadable `cuBLASLt` library in driver-preferred order.
pub fn probe_cublaslt_library(driver_version: Option<i32>) -> Option<&'static str> {
    if cfg!(target_os = "macos") {
        return None;
    }
    let candidates = cublaslt_library_candidates_for_os(driver_version, cfg!(target_os = "windows"));
    candidates
        .iter()
        .copied()
        .find(|&name| unsafe { Library::new(name) }.is_ok())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaSlotFilenames {
    pub cuda13: &'static str,
    pub cuda12: &'static str,
    pub legacy: &'static str,
    pub windows_lib_alias: Option<&'static str>,
}

/// Returns the platform-specific CUDA plugin slot filenames.
pub const fn cuda_slot_filenames_for_os(is_windows: bool) -> CudaSlotFilenames {
    if is_windows {
        CudaSlotFilenames {
            cuda13: "prism_hal_cuda13.dll",
            cuda12: "prism_hal_cuda12.dll",
            legacy: "prism_hal_cuda.dll",
            windows_lib_alias: Some("libprism_hal_cuda.dll"),
        }
    } else {
        CudaSlotFilenames {
            cuda13: "libprism_hal_cuda13.so",
            cuda12: "libprism_hal_cuda12.so",
            legacy: "libprism_hal_cuda.so",
            windows_lib_alias: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDriverPluginPlan {
    pub compatible_candidates: Vec<&'static str>,
    pub skipped: Vec<(&'static str, String)>,
}

/// Computes the ordered CUDA plugin candidate list and explicit skip diagnostics for a host driver.
pub fn cuda_plugin_plan_for_driver(driver_version: Option<i32>) -> CudaDriverPluginPlan {
    cuda_plugin_plan_for_driver_os(driver_version, cfg!(target_os = "windows"))
}

/// OS-parameterized variant of [`cuda_plugin_plan_for_driver`] for cross-platform unit testing.
pub fn cuda_plugin_plan_for_driver_os(
    driver_version: Option<i32>,
    is_windows: bool,
) -> CudaDriverPluginPlan {
    let slots = cuda_slot_filenames_for_os(is_windows);
    let mut all_slots = vec![slots.cuda13, slots.cuda12, slots.legacy];
    if let Some(alias) = slots.windows_lib_alias {
        all_slots.push(alias);
    }
    match driver_version {
        Some(v) if v >= 13000 => {
            let mut compatible = vec![slots.cuda13, slots.legacy, slots.cuda12];
            if let Some(alias) = slots.windows_lib_alias {
                compatible.push(alias);
            }
            CudaDriverPluginPlan {
                compatible_candidates: compatible,
                skipped: Vec::new(),
            }
        }
        Some(v) if v >= 12000 => {
            let mut compatible = vec![slots.cuda12, slots.legacy];
            if let Some(alias) = slots.windows_lib_alias {
                compatible.push(alias);
            }
            let reason = format!(
                "requires NVIDIA driver >= R580 (CUDA 13.0+), detected driver CUDA {}",
                format_cuda_driver_version(v)
            );
            CudaDriverPluginPlan {
                compatible_candidates: compatible,
                skipped: vec![(slots.cuda13, reason)],
            }
        }
        Some(v) => {
            let reason = format!(
                "detected NVIDIA driver CUDA {} is below minimum CUDA 12.0 baseline (Linux >= 525.60 / Windows >= 527.41)",
                format_cuda_driver_version(v)
            );
            CudaDriverPluginPlan {
                compatible_candidates: Vec::new(),
                skipped: all_slots.into_iter().map(|s| (s, reason.clone())).collect(),
            }
        }
        None => {
            let reason =
                "no NVIDIA CUDA driver (nvcuda.dll / libcuda.so.1) detected on host".to_owned();
            CudaDriverPluginPlan {
                compatible_candidates: Vec::new(),
                skipped: all_slots.into_iter().map(|s| (s, reason.clone())).collect(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_driver_candidates_include_wsl2_fallback_and_cublaslt_order_matches_driver() {
        assert_eq!(cuda_driver_library_candidates_for_os(true), &["nvcuda.dll"]);
        assert_eq!(
            cuda_driver_library_candidates_for_os(false),
            &["libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"]
        );
        assert_eq!(
            cublaslt_library_candidates_for_os(Some(13050), false),
            &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]
        );
        assert_eq!(
            cublaslt_library_candidates_for_os(Some(12080), false),
            &["libcublasLt.so.12", "libcublasLt.so.13", "libcublasLt.so"]
        );
    }
}
