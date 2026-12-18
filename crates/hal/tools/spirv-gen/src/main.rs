#![forbid(unsafe_code)]

mod ggml;
mod graph;
mod spirv;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Ggml,
    Graph,
    All,
}

struct CliArgs {
    target: Target,
    check: bool,
    no_sim: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut target: Option<Target> = None;
    let mut check = false;
    let mut no_sim = false;

    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "ggml" => {
                if target.is_some() {
                    return Err("multiple targets specified".to_string());
                }
                target = Some(Target::Ggml);
            }
            "graph" => {
                if target.is_some() {
                    return Err("multiple targets specified".to_string());
                }
                target = Some(Target::Graph);
            }
            "all" => {
                if target.is_some() {
                    return Err("multiple targets specified".to_string());
                }
                target = Some(Target::All);
            }
            "--check" => check = true,
            "--no-sim" => no_sim = true,
            "-h" | "--help" => {
                return Err(
                    "Usage: prism-spirv-gen <ggml|graph|all> [--check] [--no-sim]".to_string(),
                );
            }
            other => {
                return Err(format!(
                    "unknown argument '{other}'. Usage: prism-spirv-gen <ggml|graph|all> [--check] [--no-sim]"
                ));
            }
        }
    }

    let target = target.ok_or_else(|| {
        "missing target. Usage: prism-spirv-gen <ggml|graph|all> [--check] [--no-sim]".to_string()
    })?;

    Ok(CliArgs {
        target,
        check,
        no_sim,
    })
}

fn resolve_hal_dir() -> Result<PathBuf, String> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidate = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| "cannot resolve crates/hal from CARGO_MANIFEST_DIR".to_string())?;
    if candidate.join("csrc").is_dir() {
        return Ok(candidate.to_path_buf());
    }
    Err(format!(
        "resolved hal dir '{}' does not contain csrc/",
        candidate.display()
    ))
}

fn run_cli() -> Result<(), String> {
    let args = parse_args()?;
    let hal_dir = resolve_hal_dir()?;
    match args.target {
        Target::Ggml => ggml::run(&hal_dir, args.check, args.no_sim)?,
        Target::Graph => graph::run(&hal_dir, args.check, args.no_sim)?,
        Target::All => {
            ggml::run(&hal_dir, args.check, args.no_sim)?;
            graph::run(&hal_dir, args.check, args.no_sim)?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::FAILURE
        }
    }
}
