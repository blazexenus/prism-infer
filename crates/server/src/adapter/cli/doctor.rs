//! Local hardware, configuration, disk space, and port diagnostics (`prism doctor`).

use std::io::ErrorKind;
use std::net::TcpListener;
use std::path::{Path, PathBuf};

use clap::Args;
use prism_hal::{LocalHardwareProbeReport, probe_local_hardware_availability};
use prism_protocol::{
    AccelBackend, DEFAULT_HAL_PLUGIN_DIR, PRISM_ENGINE_VERSION, PRISM_FORMAT_VERSION, ServerConfig,
};
use serde::Serialize;

use crate::app::config::resolve_hal_plugin_dir;
use crate::domain::{BackendAvailabilityDto, BackendAvailabilityStatusDto};
use crate::infra::config::load_engine_toml_file;

use super::format::{
    MonoStyle, format_bytes, nearest_existing_ancestor, print_json, render_table,
    sample_disk_space_bytes,
};
use super::{CliContext, CliError};

/// Minimum recommended free disk space (10 GiB) before `prism doctor` emits a warning.
pub const MIN_RECOMMENDED_DISK_BYTES: u64 = 10 * 1024 * 1024 * 1024;
const DEFAULT_CACHE_DIR_SENTINEL: &str = "/var/cache/prism-infer/prism";

/// Arguments for `prism doctor`.
#[derive(Debug, Clone, Args)]
pub struct DoctorArgs {
    /// Override HAL plugin directory for probing CUDA / Vulkan shared libraries.
    #[arg(long)]
    pub hal_plugin_dir: Option<PathBuf>,
    /// Path to `engine.toml` to probe and validate (defaults to `./engine.toml`).
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,
    /// Model/cache directory to check available disk space on.
    #[arg(long, value_name = "PATH")]
    pub models_dir: Option<PathBuf>,
    /// Listen address (`host:port`) to probe bind availability (defaults to configured port or `127.0.0.1:18100`).
    #[arg(long, value_name = "ADDR")]
    pub listen: Option<String>,
}

/// Configuration file probe summary included in `prism doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConfigProbeDto {
    pub path: String,
    pub exists: bool,
    pub valid: Option<bool>,
    pub status: &'static str,
    pub models_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub listen: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Disk availability probe summary included in `prism doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiskSpaceProbeDto {
    pub target_path: String,
    pub available_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
    pub threshold_bytes: u64,
    pub low_space_warning: bool,
    pub status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Listen socket bind probe summary included in `prism doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PortProbeDto {
    pub listen_addr: String,
    pub available: bool,
    pub in_use: bool,
    pub status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Strongly typed local hardware & environment availability report emitted by `prism --json doctor`.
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
    pub config_check: ConfigProbeDto,
    pub disk_check: DiskSpaceProbeDto,
    pub port_check: PortProbeDto,
}

impl DoctorReportDto {
    fn from_probes(
        report: LocalHardwareProbeReport,
        config_check: ConfigProbeDto,
        disk_check: DiskSpaceProbeDto,
        port_check: PortProbeDto,
    ) -> Self {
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
            config_check,
            disk_check,
            port_check,
        }
    }
}

/// Executes `prism doctor`, probing local HAL backends, config, disk space, and port availability.
pub fn execute_doctor(ctx: &CliContext, args: DoctorArgs) -> Result<(), CliError> {
    execute_doctor_with_default(ctx, args, None)
}

pub fn execute_doctor_with_default(
    ctx: &CliContext,
    args: DoctorArgs,
    default_local_dir: Option<&Path>,
) -> Result<(), CliError> {
    let cwd = std::env::current_dir()?;
    let dto = collect_doctor_report(ctx, &args, &cwd, default_local_dir);
    if ctx.json {
        return print_json(&dto);
    }

    render_doctor_report(ctx, &dto);
    Ok(())
}

pub(crate) fn collect_doctor_report(
    ctx: &CliContext,
    args: &DoctorArgs,
    cwd: &Path,
    default_local_dir: Option<&Path>,
) -> DoctorReportDto {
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
    let (config_check, cfg_cache_dir) = probe_config(args.config.as_deref(), cwd);

    let disk_target = args
        .models_dir
        .clone()
        .or(cfg_cache_dir)
        .or_else(|| default_local_dir.map(Path::to_path_buf))
        .unwrap_or_else(|| cwd.to_path_buf());
    let disk_check = probe_disk_space(&disk_target, MIN_RECOMMENDED_DISK_BYTES);

    let listen_addr = args
        .listen
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| config_check.listen.clone())
        .unwrap_or_else(|| ServerConfig::default().listen);
    let port_check = probe_listen_port(&listen_addr);

    DoctorReportDto::from_probes(report, config_check, disk_check, port_check)
}

fn probe_config(explicit_config: Option<&Path>, cwd: &Path) -> (ConfigProbeDto, Option<PathBuf>) {
    let cfg_path = explicit_config
        .map(Path::to_path_buf)
        .unwrap_or_else(|| cwd.join("engine.toml"));
    let path_str = cfg_path.display().to_string();
    if !cfg_path.is_file() {
        return (
            ConfigProbeDto {
                path: path_str,
                exists: false,
                valid: None,
                status: "missing",
                models_count: 0,
                listen: None,
                error: None,
            },
            None,
        );
    }
    match load_engine_toml_file(&cfg_path) {
        Ok(parsed) => {
            let cache_dir = {
                let trimmed = parsed.hardware.prism_cache_dir.trim();
                (!trimmed.is_empty()
                    && (trimmed != DEFAULT_CACHE_DIR_SENTINEL || Path::new(trimmed).exists()))
                .then(|| PathBuf::from(trimmed))
            };
            let listen = (!parsed.server.listen.trim().is_empty())
                .then(|| parsed.server.listen.clone());
            (
                ConfigProbeDto {
                    path: path_str,
                    exists: true,
                    valid: Some(true),
                    status: "ok",
                    models_count: parsed.models.len(),
                    listen,
                    error: None,
                },
                cache_dir,
            )
        }
        Err(err) => (
            ConfigProbeDto {
                path: path_str,
                exists: true,
                valid: Some(false),
                status: "invalid",
                models_count: 0,
                listen: None,
                error: Some(err.to_string()),
            },
            None,
        ),
    }
}

pub(crate) fn probe_disk_space(target_dir: &Path, threshold_bytes: u64) -> DiskSpaceProbeDto {
    let effective = nearest_existing_ancestor(target_dir).unwrap_or_else(|| target_dir.to_path_buf());
    let target_path = effective.display().to_string();
    let Some((avail, total)) = sample_disk_space_bytes(&effective) else {
        return DiskSpaceProbeDto {
            target_path,
            available_bytes: None,
            total_bytes: None,
            threshold_bytes,
            low_space_warning: false,
            status: "unknown",
            note: Some("unable to query filesystem free space on this platform".to_owned()),
        };
    };
    let low_space_warning = avail < threshold_bytes;
    let (status, note) = if low_space_warning {
        (
            "warning",
            Some(format!(
                "free disk space ({}) is below recommended {} threshold",
                format_bytes(avail),
                format_bytes(threshold_bytes)
            )),
        )
    } else {
        ("ok", None)
    };
    DiskSpaceProbeDto {
        target_path,
        available_bytes: Some(avail),
        total_bytes: Some(total),
        threshold_bytes,
        low_space_warning,
        status,
        note,
    }
}

pub(crate) fn probe_listen_port(listen_addr: &str) -> PortProbeDto {
    match TcpListener::bind(listen_addr) {
        Ok(listener) => {
            drop(listener);
            PortProbeDto {
                listen_addr: listen_addr.to_owned(),
                available: true,
                in_use: false,
                status: "available",
                note: None,
            }
        }
        Err(err) if err.kind() == ErrorKind::AddrInUse => PortProbeDto {
            listen_addr: listen_addr.to_owned(),
            available: false,
            in_use: true,
            status: "in_use",
            note: Some("address already in use (another prism daemon or service may be listening)".to_owned()),
        },
        Err(err) => PortProbeDto {
            listen_addr: listen_addr.to_owned(),
            available: false,
            in_use: false,
            status: "error",
            note: Some(err.to_string()),
        },
    }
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

    let cfg_badge = match dto.config_check.status {
        "ok" => format!("● {}", style.bold("ok")),
        "missing" => format!("○ {}", style.dim("not present")),
        _ => style.inverse(" ■ INVALID "),
    };
    println!(
        "  Config ({}):  {}  models={}{}",
        dto.config_check.path,
        cfg_badge,
        dto.config_check.models_count,
        dto.config_check
            .error
            .as_deref()
            .map_or_else(String::new, |e| format!(" ({e})"))
    );

    let disk_badge = match dto.disk_check.status {
        "ok" => format!("● {}", style.bold("ok")),
        "warning" => style.inverse(" ■ LOW SPACE "),
        _ => style.dim("unknown"),
    };
    let disk_avail = dto
        .disk_check
        .available_bytes
        .map_or_else(|| "?".to_owned(), format_bytes);
    let disk_total = dto
        .disk_check
        .total_bytes
        .map_or_else(|| "?".to_owned(), format_bytes);
    println!(
        "  Disk ({}):    {}  {} free / {} total{}",
        dto.disk_check.target_path,
        disk_badge,
        disk_avail,
        disk_total,
        dto.disk_check
            .note
            .as_deref()
            .map_or_else(String::new, |n| format!(" ({n})"))
    );

    let port_badge = match dto.port_check.status {
        "available" => format!("● {}", style.bold("available")),
        "in_use" => format!("○ {}", style.bold("in_use")),
        _ => style.inverse(" ■ ERROR "),
    };
    println!(
        "  Port ({}):    {}{}",
        dto.port_check.listen_addr,
        port_badge,
        dto.port_check
            .note
            .as_deref()
            .map_or_else(String::new, |n| format!(" ({n})"))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_probes_config_disk_and_port_states_accurately()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let (missing_cfg, _) = probe_config(None, tmp.path());
        assert!(!missing_cfg.exists);
        assert_eq!(missing_cfg.status, "missing");
        assert_eq!(missing_cfg.valid, None);

        let toml_path = tmp.path().join("engine.toml");
        std::fs::write(
            &toml_path,
            "[server]\nlisten = \"127.0.0.1:18199\"\n[[models]]\nid = \"m1\"\npath = \"/tmp/m1\"\n",
        )?;
        let (valid_cfg, _) = probe_config(None, tmp.path());
        assert!(valid_cfg.exists);
        assert_eq!(valid_cfg.valid, Some(true));
        assert_eq!(valid_cfg.status, "ok");
        assert_eq!(valid_cfg.models_count, 1);
        assert_eq!(valid_cfg.listen.as_deref(), Some("127.0.0.1:18199"));

        let bad_path = tmp.path().join("bad.toml");
        std::fs::write(&bad_path, "[unknown_key]\nx = 1\n")?;
        let (invalid_cfg, _) = probe_config(Some(&bad_path), tmp.path());
        assert!(invalid_cfg.exists);
        assert_eq!(invalid_cfg.valid, Some(false));
        assert_eq!(invalid_cfg.status, "invalid");
        assert!(invalid_cfg.error.is_some());

        // Port probe: bound listener must report in_use, unbound ephemeral port must be available.
        let occupied = TcpListener::bind("127.0.0.1:0")?;
        let occ_addr = occupied.local_addr()?.to_string();
        let occ_probe = probe_listen_port(&occ_addr);
        assert!(!occ_probe.available);
        assert!(occ_probe.in_use);
        assert_eq!(occ_probe.status, "in_use");
        drop(occupied);

        // Probe an OS-assigned ephemeral port to avoid TOCTOU races with concurrent test listeners.
        let free_probe = probe_listen_port("127.0.0.1:0");
        assert!(free_probe.available);
        assert!(!free_probe.in_use);
        assert_eq!(free_probe.status, "available");

        // Disk check on temp dir with absurdly high threshold triggers low_space_warning cleanly.
        #[cfg(unix)]
        {
            let ok_disk = probe_disk_space(tmp.path(), 1);
            assert_eq!(ok_disk.status, "ok");
            assert!(!ok_disk.low_space_warning);

            let warn_disk = probe_disk_space(tmp.path(), u64::MAX);
            assert_eq!(warn_disk.status, "warning");
            assert!(warn_disk.low_space_warning);
            assert!(warn_disk.note.is_some());
        }
        Ok(())
    }
}
