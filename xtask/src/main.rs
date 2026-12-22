#![forbid(unsafe_code)]

mod check_arch;
mod ci_tools;
mod collect_notices;
mod package_release;
mod stress_bench;
mod util;
mod verify_release;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use crate::ci_tools::VerifyVersionArgs;
use crate::package_release::{PackageArgs, PackageMode, Platform};
use crate::stress_bench::StressBenchArgs;
use crate::util::find_repo_root;
use crate::verify_release::{BackendArg, VerifyArgs};

#[derive(Debug, Parser)]
#[command(name = "xtask", about = "prism-infer engineering & release automation")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Check 4-crate boundaries, unsafe fences, server hexagonal layers, and Web FSD layers.
    CheckArch,

    /// Verify generated Vulkan SPIR-V C headers against crates/hal/tools/spirv-gen.
    CheckSpirv,

    /// Inventory installed Cargo & npm dependencies and write target/DEPENDENCIES.txt.
    CollectNotices,

    /// Package CLI archives and collect GUI installers.
    PackageRelease {
        #[arg(value_enum)]
        platform: Platform,
        #[arg(long, value_enum)]
        mode: Option<PackageMode>,
        #[arg(long)]
        binary: Option<PathBuf>,
        #[arg(long = "bundle-dir", visible_alias = "gui-bundle-dir")]
        bundle_dir: Option<PathBuf>,
        #[arg(long)]
        plugins: Option<PathBuf>,
        #[arg(long)]
        notices: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = "", allow_hyphen_values = true)]
        label: String,
    },

    /// Smoke-test an extracted local CLI package and optionally run a fixed chat benchmark.
    VerifyRelease {
        package: PathBuf,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        allow_no_model: bool,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long)]
        thinking: bool,
        #[arg(long)]
        batch_dir: Option<String>,
    },

    /// Validate VERSION, Cargo.toml, git tag, and prerelease label, writing GITHUB_OUTPUT if set.
    VerifyVersion {
        #[arg(long, env = "INPUT_LABEL", default_value = "", allow_hyphen_values = true)]
        label: String,
        #[arg(long, env = "GITHUB_REF_TYPE", default_value = "")]
        ref_type: String,
        #[arg(long, env = "GITHUB_REF_NAME", default_value = "")]
        ref_name: String,
        #[arg(long, env = "GITHUB_OUTPUT")]
        github_output: Option<PathBuf>,
    },

    /// Verify platform binary ABI guardrails (macOS minos via otool -l, Linux GLIBC via readelf -V).
    CheckBinaryAbi {
        #[arg(long)]
        macos_minos: Option<PathBuf>,
        #[arg(long, default_value = "13.0")]
        expected: String,
        #[arg(long, num_args = 1..)]
        linux_glibc: Vec<PathBuf>,
        #[arg(long, default_value = "2.35.0")]
        max: String,
    },

    /// Generate target/tauri-gui-config.json bundling sidecar binary and optional platform HAL plugins.
    WriteTauriGuiConfig {
        #[arg(long)]
        hal_glob: Option<String>,
        #[arg(long)]
        sidecar: Option<String>,
        #[arg(long, default_value = "target/tauri-gui-config.json")]
        out: PathBuf,
    },

    /// Extract a .zip archive into the destination directory.
    ExtractZip {
        archive: PathBuf,
        dest: PathBuf,
    },

    /// Read `doctor --json` output from stdin and assert selected_backend and backends are non-empty.
    CheckDoctorJson,

    /// Run Wave P0 L1-L5 stress benchmarks, persist JSON/Markdown baselines, or diff two baselines.
    StressBench(StressBenchArgs),
}

fn run() -> Result<i32, String> {
    let cli = Cli::parse();
    match cli.command {
        Commands::CheckArch => {
            let root = find_repo_root()?;
            check_arch::run_check_arch(&root)
        }
        Commands::CheckSpirv => {
            let root = find_repo_root()?;
            ci_tools::run_check_spirv(&root)
        }
        Commands::CollectNotices => {
            let root = find_repo_root()?;
            collect_notices::run_collect_notices(&root)?;
            Ok(0)
        }
        Commands::PackageRelease {
            platform,
            mode,
            binary,
            bundle_dir,
            plugins,
            notices,
            out,
            label,
        } => {
            let root = find_repo_root()?;
            package_release::run_package_release(
                &root,
                PackageArgs {
                    platform,
                    mode,
                    binary,
                    bundle_dir,
                    plugins,
                    notices,
                    out,
                    label,
                },
            )?;
            Ok(0)
        }
        Commands::VerifyRelease {
            package,
            model,
            allow_no_model,
            backend,
            runs,
            thinking,
            batch_dir,
        } => {
            verify_release::run_verify_release(VerifyArgs {
                package,
                model,
                allow_no_model,
                backend,
                runs,
                thinking,
                batch_dir,
            })?;
            Ok(0)
        }
        Commands::VerifyVersion {
            label,
            ref_type,
            ref_name,
            github_output,
        } => {
            let root = find_repo_root()?;
            ci_tools::verify_version(
                &root,
                VerifyVersionArgs {
                    label,
                    ref_type,
                    ref_name,
                    github_output,
                },
            )?;
            Ok(0)
        }
        Commands::CheckBinaryAbi {
            macos_minos,
            expected,
            linux_glibc,
            max,
        } => {
            ci_tools::check_binary_abi(
                macos_minos.as_deref(),
                &expected,
                &linux_glibc,
                &max,
            )?;
            Ok(0)
        }
        Commands::WriteTauriGuiConfig {
            hal_glob,
            sidecar,
            out,
        } => {
            let root = find_repo_root()?;
            let out_path = if out.is_absolute() {
                out
            } else {
                root.join(out)
            };
            ci_tools::write_tauri_gui_config(
                hal_glob.as_deref(),
                sidecar.as_deref(),
                &out_path,
            )?;
            Ok(0)
        }
        Commands::ExtractZip { archive, dest } => {
            ci_tools::extract_zip(&archive, &dest)?;
            Ok(0)
        }
        Commands::CheckDoctorJson => {
            ci_tools::check_doctor_json_stdin()?;
            Ok(0)
        }
        Commands::StressBench(args) => {
            let root = find_repo_root()?;
            stress_bench::run_stress_bench(&root, args)?;
            Ok(0)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(0) => ExitCode::SUCCESS,
        Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        Err(err) => {
            eprintln!("xtask error: {err}");
            ExitCode::FAILURE
        }
    }
}
