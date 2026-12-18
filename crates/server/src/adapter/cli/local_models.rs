//! Local model cache listing (`prism ls --local`) and guarded deletion (`prism rm`).

use std::collections::HashSet;
use std::io::{IsTerminal, Write};
use std::path::{Component, Path, PathBuf};

use clap::Args;
use serde::Serialize;

use crate::infra::config::load_engine_toml_file;

use super::format::{format_bytes, print_json, render_table};
use super::manage::execute_ps;
use super::{CliContext, CliError};

const DEFAULT_CACHE_DIR_SENTINEL: &str = "/var/cache/prism-infer/prism";

#[derive(Debug, Clone, Args)]
pub struct PsArgs {
    /// Scan locally downloaded/packed model artifacts instead of querying a running daemon.
    #[arg(long, default_value_t = false)]
    pub local: bool,
    /// Override local model directory to scan (used with `--local`).
    #[arg(long, value_name = "PATH")]
    pub dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct RmArgs {
    /// Local model directory/file name (or direct child path under managed root) to delete.
    pub model: String,
    /// Override managed local model root directory.
    #[arg(long, value_name = "PATH")]
    pub dir: Option<PathBuf>,
    /// Skip interactive confirmation prompt (required in non-interactive mode).
    #[arg(short = 'y', long, default_value_t = false)]
    pub yes: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum LocalModelFormat {
    #[serde(rename = "GGUF")]
    Gguf,
    #[serde(rename = "Safetensors")]
    Safetensors,
    #[serde(rename = ".prism")]
    Prism,
}

impl LocalModelFormat {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "GGUF",
            Self::Safetensors => "Safetensors",
            Self::Prism => ".prism",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LocalModelEntry {
    pub name: String,
    pub format: LocalModelFormat,
    pub size_bytes: u64,
    pub path: String,
    pub root_dir: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalModelsReport {
    pub root_dirs: Vec<String>,
    pub models: Vec<LocalModelEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RmModelReport {
    pub removed: String,
    pub path: String,
    pub format: LocalModelFormat,
    pub freed_bytes: u64,
}

pub async fn execute_ps_or_ls(ctx: &CliContext, args: PsArgs) -> Result<(), CliError> {
    execute_ps_or_ls_with_default(ctx, args, None).await
}

pub async fn execute_ps_or_ls_with_default(
    ctx: &CliContext,
    args: PsArgs,
    default_local_dir: Option<&Path>,
) -> Result<(), CliError> {
    if !args.local {
        return execute_ps(ctx).await;
    }
    let cwd = std::env::current_dir()?;
    let roots = resolve_local_model_roots(args.dir.as_deref(), default_local_dir, &cwd)?;
    let models = scan_local_models_in_dirs(&roots)?;
    let report = LocalModelsReport {
        root_dirs: roots.iter().map(|p| p.display().to_string()).collect(),
        models,
    };

    if ctx.json {
        return print_json(&report);
    }

    let style = ctx.style();
    if report.models.is_empty() {
        println!("{}", style.dim("no local models found"));
        return Ok(());
    }
    let rows: Vec<Vec<String>> = report
        .models
        .iter()
        .map(|m| {
            vec![
                style.bold(&m.name),
                m.format.as_str().to_owned(),
                format_bytes(m.size_bytes),
                style.dim(&m.path),
            ]
        })
        .collect();
    print!(
        "{}",
        render_table(
            &["MODEL", "FORMAT", "SIZE", "PATH"],
            &rows,
            &[false, false, true, false],
            style,
        )
    );
    Ok(())
}

pub fn execute_rm(ctx: &CliContext, args: RmArgs) -> Result<(), CliError> {
    execute_rm_with_default(ctx, args, None)
}

pub fn execute_rm_with_default(
    ctx: &CliContext,
    args: RmArgs,
    default_local_dir: Option<&Path>,
) -> Result<(), CliError> {
    let cwd = std::env::current_dir()?;
    let managed_root = resolve_managed_rm_root(args.dir.as_deref(), default_local_dir, &cwd)?;
    let target = resolve_direct_child_for_rm(&managed_root, &args.model)?;

    let meta = std::fs::symlink_metadata(&target)?;
    let (format, size_bytes) = if meta.is_dir() {
        let fmt = detect_dir_model_format(&target).unwrap_or(LocalModelFormat::Safetensors);
        (fmt, compute_path_disk_bytes(&target))
    } else {
        let fmt = detect_file_model_format(&target).unwrap_or(LocalModelFormat::Gguf);
        (fmt, meta.len())
    };
    let display_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&args.model)
        .to_owned();

    if !args.yes {
        if ctx.json || !std::io::stdin().is_terminal() {
            return Err(CliError::usage(format!(
                "refusing to remove '{}' without --yes in non-interactive mode (pass -y / --yes to confirm)",
                target.display()
            )));
        }
        eprint!(
            "Remove local model '{}' ({}, {}) at {}? [y/N]: ",
            display_name,
            format.as_str(),
            format_bytes(size_bytes),
            target.display()
        );
        let _ = std::io::stderr().flush();
        let mut answer = String::new();
        std::io::stdin().read_line(&mut answer)?;
        let confirmed = matches!(
            answer.trim().to_ascii_lowercase().as_str(),
            "y" | "yes"
        );
        if !confirmed {
            println!("aborted; model not removed");
            return Ok(());
        }
    }

    if meta.is_dir() {
        std::fs::remove_dir_all(&target)?;
    } else {
        std::fs::remove_file(&target)?;
    }

    let report = RmModelReport {
        removed: display_name.clone(),
        path: target.display().to_string(),
        format,
        freed_bytes: size_bytes,
    };
    if ctx.json {
        return print_json(&report);
    }
    let style = ctx.style();
    println!(
        "{} removed {} ({}, freed {})",
        style.bold("prism rm"),
        style.bold(&display_name),
        format.as_str(),
        format_bytes(size_bytes)
    );
    Ok(())
}

fn configured_prism_cache_dir(cwd: &Path) -> Option<PathBuf> {
    let cfg_path = cwd.join("engine.toml");
    if !cfg_path.is_file() {
        return None;
    }
    let parsed = load_engine_toml_file(&cfg_path).ok()?;
    let trimmed = parsed.hardware.prism_cache_dir.trim();
    if trimmed.is_empty() || trimmed == DEFAULT_CACHE_DIR_SENTINEL {
        return None;
    }
    Some(PathBuf::from(trimmed))
}

pub fn resolve_local_model_roots(
    explicit_dir: Option<&Path>,
    ctx_local_dir: Option<&Path>,
    cwd: &Path,
) -> Result<Vec<PathBuf>, CliError> {
    if let Some(dir) = explicit_dir {
        if !dir.exists() || !dir.is_dir() {
            return Err(CliError::usage(format!(
                "local model directory does not exist or is not a directory: {}",
                dir.display()
            )));
        }
        return Ok(vec![dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())]);
    }

    let mut candidates = Vec::new();
    if let Some(cfg_dir) = configured_prism_cache_dir(cwd) {
        candidates.push(cfg_dir);
    }
    if let Some(ctx_dir) = ctx_local_dir {
        candidates.push(ctx_dir.to_path_buf());
    }
    candidates.push(cwd.join("models"));

    let mut seen = HashSet::new();
    let mut roots = Vec::new();
    for cand in candidates {
        if !cand.is_dir() {
            continue;
        }
        let canonical = cand.canonicalize().unwrap_or(cand);
        if seen.insert(canonical.clone()) {
            roots.push(canonical);
        }
    }
    Ok(roots)
}

fn resolve_managed_rm_root(
    explicit_dir: Option<&Path>,
    ctx_local_dir: Option<&Path>,
    cwd: &Path,
) -> Result<PathBuf, CliError> {
    let roots = resolve_local_model_roots(explicit_dir, ctx_local_dir, cwd)?;
    roots.into_iter().next().ok_or_else(|| {
        CliError::usage(
            "no local model cache directory exists (pass --dir <PATH> to specify the managed root)"
                .to_owned(),
        )
    })
}

/// Validates that `model_or_path` resolves strictly to a direct, non-symlink child of `managed_root`.
pub fn resolve_direct_child_for_rm(
    managed_root: &Path,
    model_or_path: &str,
) -> Result<PathBuf, CliError> {
    let trimmed = model_or_path.trim();
    if trimmed.is_empty() {
        return Err(CliError::usage("model name or path must not be empty"));
    }
    let canonical_root = managed_root.canonicalize().map_err(|e| {
        CliError::usage(format!(
            "cannot resolve managed model directory '{}': {e}",
            managed_root.display()
        ))
    })?;
    let raw_path = Path::new(trimmed);
    let mut normal_count = 0usize;
    for comp in raw_path.components() {
        match comp {
            Component::ParentDir => {
                return Err(CliError::usage(format!(
                    "unsafe path traversal in '{trimmed}' is not allowed"
                )));
            }
            Component::Normal(_) => normal_count += 1,
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }

    let candidate = if normal_count == 1 && !raw_path.is_absolute() && raw_path.parent().is_none_or(|p| p.as_os_str().is_empty() || p == Path::new(".")) {
        let Some(name) = raw_path.file_name() else {
            return Err(CliError::usage(format!("invalid model entry '{trimmed}'")));
        };
        canonical_root.join(name)
    } else {
        let Some(parent) = raw_path.parent().filter(|p| !p.as_os_str().is_empty()) else {
            return Err(CliError::usage(format!(
                "'{trimmed}' must be a direct child entry under '{}'",
                canonical_root.display()
            )));
        };
        let canonical_parent = parent.canonicalize().map_err(|_| {
            CliError::usage(format!(
                "'{trimmed}' is not inside managed directory '{}'",
                canonical_root.display()
            ))
        })?;
        if canonical_parent != canonical_root {
            return Err(CliError::usage(format!(
                "refusing to delete '{trimmed}': only direct entries under '{}' may be removed",
                canonical_root.display()
            )));
        }
        let Some(name) = raw_path.file_name() else {
            return Err(CliError::usage(format!("invalid model entry '{trimmed}'")));
        };
        canonical_root.join(name)
    };

    if candidate == canonical_root {
        return Err(CliError::usage("refusing to delete managed model root directory"));
    }
    let meta = std::fs::symlink_metadata(&candidate).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            CliError::runtime(format!(
                "local model '{trimmed}' not found in '{}'",
                canonical_root.display()
            ))
        } else {
            CliError::runtime(e.to_string())
        }
    })?;
    if meta.file_type().is_symlink() {
        return Err(CliError::usage(format!(
            "refusing to delete symlink '{trimmed}' under managed directory"
        )));
    }
    Ok(candidate)
}

pub fn scan_local_models_in_dirs(roots: &[PathBuf]) -> Result<Vec<LocalModelEntry>, CliError> {
    let mut entries = Vec::new();
    for root in roots {
        let Ok(read_dir) = std::fs::read_dir(root) else {
            continue;
        };
        let root_str = root.display().to_string();
        for item in read_dir.flatten() {
            let Ok(ft) = item.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let path = item.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if fname.starts_with('.') {
                continue;
            }
            if ft.is_file() {
                if let Some(format) = detect_file_model_format(&path) {
                    let stem = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(fname)
                        .to_owned();
                    let size_bytes = item.metadata().map_or(0, |m| m.len());
                    entries.push(LocalModelEntry {
                        name: stem,
                        format,
                        size_bytes,
                        path: path.display().to_string(),
                        root_dir: root_str.clone(),
                    });
                }
            } else if ft.is_dir()
                && let Some(format) = detect_dir_model_format(&path)
            {
                let size_bytes = compute_path_disk_bytes(&path);
                entries.push(LocalModelEntry {
                    name: fname.to_owned(),
                    format,
                    size_bytes,
                    path: path.display().to_string(),
                    root_dir: root_str.clone(),
                });
            }
        }
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    Ok(entries)
}

fn is_gguf_sidecar_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("mmproj") || lower.contains("-mmproj") || lower.contains("_mmproj")
}

fn detect_file_model_format(path: &Path) -> Option<LocalModelFormat> {
    let fname = path.file_name().and_then(|s| s.to_str())?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())?
        .to_ascii_lowercase();
    match ext.as_str() {
        "prism" => Some(LocalModelFormat::Prism),
        "gguf" if !is_gguf_sidecar_filename(fname) => Some(LocalModelFormat::Gguf),
        _ => None,
    }
}

fn detect_dir_model_format(dir: &Path) -> Option<LocalModelFormat> {
    let read_dir = std::fs::read_dir(dir).ok()?;
    let mut has_config_json = false;
    let mut has_safetensors = false;
    let mut has_gguf = false;
    let mut has_prism = false;
    for item in read_dir.flatten() {
        let Ok(ft) = item.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let path = item.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.eq_ignore_ascii_case("config.json") {
            has_config_json = true;
            continue;
        }
        let Some(ext) = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
        else {
            continue;
        };
        match ext.as_str() {
            "safetensors" => has_safetensors = true,
            "gguf" if !is_gguf_sidecar_filename(fname) => has_gguf = true,
            "prism" => has_prism = true,
            _ => {}
        }
    }
    if has_safetensors || (has_config_json && !has_gguf && !has_prism) {
        Some(LocalModelFormat::Safetensors)
    } else if has_gguf {
        Some(LocalModelFormat::Gguf)
    } else if has_prism {
        Some(LocalModelFormat::Prism)
    } else {
        None
    }
}

fn compute_path_disk_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file()
                && let Ok(m) = entry.metadata()
            {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

#[cfg(test)]
#[path = "local_models_tests.rs"]
mod tests;
