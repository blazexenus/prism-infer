//! Local hardware & HAL plugin availability diagnostics (`prism doctor`).

use std::path::{Path, PathBuf};

use clap::Args;
use prism_hal::{LocalHardwareProbeReport, probe_local_hardware_availability};
use prism_protocol::{
    AccelBackend, DEFAULT_HAL_PLUGIN_DIR, PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION,
};
use serde::Serialize;

use crate::app::config::resolve_hal_plugin_dir;
use crate::domain::{BackendAvailabilityDto, BackendAvailabilityStatusDto};

use super::format::{MonoStyle, format_bytes, print_json, render_table};
use super::{CliContext, CliError};

/// Arguments for `prism doctor`.
#[derive(Debug, Clone, Args)]
pub struct DoctorArgs {
    /// Override HAL plugin directory for probing CUDA / Vulkan shared libraries.
    #[arg(long)]
    pub hal_plugin_dir: Option<PathBuf>,
}

/// Strongly typed local hardware availability report emitted by `prism --json doctor`.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorReportDto {
    pub engine_version: &'static str,
    pub format_version: u32,
    pub os: String,
    pub arch: String,
    pub abi_version: u32,
    pub plugin_dir: Option<String>,
    pub nvidia_driver_cuda_version: Option<i32>,
    pub nvidia_driver_cuda: Option<String>,
    pub cublaslt_library: Option<String>,
    pub cpu_simd_arch: String,
    pub selected_backend: AccelBackend,
    pub selected_id: String,
    pub backends: Vec<BackendAvailabilityDto>,
}

impl From<LocalHardwareProbeReport> for DoctorReportDto {
    fn from(report: LocalHardwareProbeReport) -> Self {
        Self {
            engine_version: PRISM_ENGINE_VERSION,
            format_version: PRISM_FORMAT_VERSION,
            os: report.os,
            arch: report.arch,
            abi_version: report.abi_version,
            plugin_dir: report.plugin_dir.map(|p| p.display().to_string()),
            nvidia_driver_cuda_version: report.nvidia_driver_cuda_version,
            nvidia_driver_cuda: report.nvidia_driver_cuda,
            cublaslt_library: report.cublaslt_library,
            cpu_simd_arch: report.cpu_simd_arch,
            selected_backend: report.selected_backend,
            selected_id: report.selected_id,
            backends: report
                .backends
                .iter()
                .map(BackendAvailabilityDto::from)
                .collect(),
        }
    }
}

/// Executes `prism doctor`, probing all local HAL compute backends without modifying system state.
pub fn execute_doctor(ctx: &CliContext, args: DoctorArgs) -> Result<(), CliError> {
    let plugin_dir = resolve_hal_plugin_dir(
        args.hal_plugin_dir
            .as_deref()
            .or(ctx.hal_plugin_dir.as_deref()),
        None,
        ctx.exe_dir.as_deref(),
        ctx.env_hal_dir.as_deref(),
        Path::new(DEFAULT_HAL_PLUGIN_DIR),
        AccelBackend::Auto,
    );
    let report = probe_local_hardware_availability(plugin_dir.as_deref());
    let dto = DoctorReportDto::from(report);
    if ctx.json {
        return print_json(&dto);
    }

    render_doctor_report(ctx, &dto);
    Ok(())
}

fn render_doctor_report(ctx: &CliContext, dto: &DoctorReportDto) {
    let style = ctx.style();
    println!(
        "{}  {}  {}",
        style.bold("prism doctor"),
        dto.engine_version,
        style.dim(&format!("(format v{} · HAL ABI {})", dto.format_version, dto.abi_version))
    );
    println!(
        "  Version:           {} (format v{})",
        dto.engine_version, dto.format_version
    );
    println!("  OS / Arch:         {}/{}", dto.os, dto.arch);
    println!("  HAL ABI:           {}", dto.abi_version);
    println!(
        "  Selected Backend:  {} ({})",
        style.bold(&dto.selected_id),
        dto.selected_backend.as_str()
    );
    println!("  CPU SIMD ISA:      {}", dto.cpu_simd_arch);
    println!(
        "  NVIDIA Driver:     {}",
        dto.nvidia_driver_cuda.as_deref().unwrap_or("not detected")
    );
    println!(
        "  cuBLASLt:          {}",
        dto.cublaslt_library.as_deref().unwrap_or("not detected")
    );
    println!(
        "  Plugin Dir:        {}",
        dto.plugin_dir.as_deref().unwrap_or("none")
    );
    println!();

    let rows: Vec<Vec<String>> = dto
        .backends
        .iter()
        .map(|entry| {
            vec![
                format!("{} ({})", style.bold(&entry.display_name), entry.id),
                format_availability_status(entry.status, style),
                if entry.selected {
                    style.bold("yes")
                } else {
                    style.dim("-")
                },
                entry.source.clone(),
                format_device_features(entry),
                entry
                    .reason
                    .clone()
                    .unwrap_or_else(|| style.dim("-")),
            ]
        })
        .collect();

    print!(
        "{}",
        render_table(
            &[
                "BACKEND",
                "STATUS",
                "ACTIVE",
                "SOURCE",
                "DEVICE / FEATURES",
                "NOTES",
            ],
            &rows,
            &[false; 6],
            style,
        )
    );
}

fn format_availability_status(status: BackendAvailabilityStatusDto, style: MonoStyle) -> String {
    match status {
        BackendAvailabilityStatusDto::Available => format!("● {}", style.bold(status.as_str())),
        BackendAvailabilityStatusDto::Standby => format!("○ {}", status.as_str()),
        BackendAvailabilityStatusDto::Unavailable => style.dim(status.as_str()),
        BackendAvailabilityStatusDto::NotBundled => style.dim(status.as_str()),
        BackendAvailabilityStatusDto::NotApplicable => style.dim(status.as_str()),
    }
}

fn format_device_features(entry: &BackendAvailabilityDto) -> String {
    let mut parts = Vec::new();
    if let Some(device) = entry.device_name.as_deref() {
        let mut dev_desc = device.to_owned();
        let mut meta = Vec::new();
        if let Some(arch) = entry.arch_tag.as_deref() {
            meta.push(arch.to_owned());
        }
        if let Some(mem) = entry.memory_bytes {
            meta.push(format_bytes(mem));
        }
        if !meta.is_empty() {
            dev_desc.push_str(&format!(" ({})", meta.join(", ")));
        }
        parts.push(dev_desc);
    }
    if !entry.features.is_empty() {
        parts.push(format!("[{}]", entry.features.join(", ")));
    }
    if parts.is_empty() {
        "-".to_owned()
    } else {
        parts.join(" ")
    }
}
