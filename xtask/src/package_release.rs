use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use clap::ValueEnum;
use flate2::Compression;
use flate2::write::GzEncoder;
use zip::CompressionMethod;
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use crate::ci_tools::validate_preview_label;
use crate::util::{read_cargo_workspace_version, read_version, sha256_file};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Platform {
    #[value(name = "macos-arm64")]
    MacosArm64,
    #[value(name = "windows-x64")]
    WindowsX64,
    #[value(name = "linux-arm64")]
    LinuxArm64,
    #[value(name = "linux-x64")]
    LinuxX64,
}

impl Platform {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MacosArm64 => "macos-arm64",
            Self::WindowsX64 => "windows-x64",
            Self::LinuxArm64 => "linux-arm64",
            Self::LinuxX64 => "linux-x64",
        }
    }

    fn is_windows(self) -> bool {
        matches!(self, Self::WindowsX64)
    }

    fn is_macos(self) -> bool {
        matches!(self, Self::MacosArm64)
    }

    fn plugins(self) -> &'static [&'static str] {
        match self {
            Self::WindowsX64 => &[
                "prism_hal_cuda13.dll",
                "prism_hal_cuda12.dll",
                "prism_hal_cuda.dll",
                "prism_hal_vulkan.dll",
            ],
            Self::LinuxX64 | Self::LinuxArm64 => &[
                "libprism_hal_cuda13.so",
                "libprism_hal_cuda12.so",
                "libprism_hal_cuda.so",
                "libprism_hal_vulkan.so",
            ],
            Self::MacosArm64 => &[],
        }
    }

    fn gui_targets(self) -> &'static [(&'static str, &'static str, &'static str)] {
        match self {
            Self::MacosArm64 => &[("dmg", ".dmg", ".dmg")],
            Self::WindowsX64 => &[
                ("nsis", "-setup.exe", "-setup.exe"),
                ("msi", ".msi", ".msi"),
            ],
            Self::LinuxX64 | Self::LinuxArm64 => &[
                ("deb", ".deb", ".deb"),
                ("appimage", ".AppImage", ".AppImage"),
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PackageMode {
    Cli,
    Gui,
}

fn git_sha(root: &Path) -> String {
    let out = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(root)
        .output();
    match out {
        Ok(output) if output.status.success() => {
            let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if s.is_empty() {
                "unknown".to_string()
            } else {
                s
            }
        }
        _ => "unknown".to_string(),
    }
}

fn builtin_backends(platform: Platform) -> &'static str {
    if platform.is_macos() {
        "Metal 4/3, CPU Accelerate"
    } else {
        "CPU"
    }
}

fn validate_release_meta(root: &Path, label: &str) -> Result<String, String> {
    let version = read_version(root)?;
    let cargo_version = read_cargo_workspace_version(root)?;
    if cargo_version != version {
        return Err("VERSION and Cargo workspace version disagree".to_string());
    }
    validate_preview_label(label)?;
    Ok(version)
}

fn write_sha256(artifact: &Path, out: &Path) -> Result<PathBuf, String> {
    let digest = sha256_file(artifact)?;
    let file_name = artifact
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("artifact has invalid filename: {}", artifact.display()))?;
    let checksum = out.join(format!("{file_name}.sha256"));
    let line = format!("{digest}  {file_name}\n");
    fs::write(&checksum, line.as_bytes())
        .map_err(|e| format!("failed to write {}: {e}", checksum.display()))?;
    Ok(checksum)
}

#[cfg(unix)]
fn set_unix_mode(path: &Path, mode: u32) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
        .map_err(|e| format!("failed to chmod {}: {e}", path.display()))
}

#[cfg(not(unix))]
fn set_unix_mode(_path: &Path, _mode: u32) -> Result<(), String> {
    Ok(())
}

fn write_zip_archive(
    archive_path: &Path,
    folder: &Path,
    archive_root_name: &str,
    exe_name: &str,
) -> Result<(), String> {
    let out_file = File::create(archive_path)
        .map_err(|e| format!("failed to create {}: {e}", archive_path.display()))?;
    let mut zip = ZipWriter::new(out_file);

    let mut entries: Vec<PathBuf> = fs::read_dir(folder)
        .map_err(|e| format!("failed to read {}: {e}", folder.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    entries.sort();

    for entry in entries {
        if !entry.is_file() {
            continue;
        }
        let Some(fname) = entry.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let mode = if fname == exe_name { 0o755 } else { 0o644 };
        let opts = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Deflated)
            .system(zip::System::Unix)
            .unix_permissions(mode);
        let arc_name = format!("{archive_root_name}/{fname}");
        zip.start_file(&arc_name, opts)
            .map_err(|e| format!("failed to start zip entry {arc_name}: {e}"))?;
        let mut src = File::open(&entry)
            .map_err(|e| format!("failed to open {}: {e}", entry.display()))?;
        io::copy(&mut src, &mut zip)
            .map_err(|e| format!("failed to write zip entry {arc_name}: {e}"))?;
    }

    zip.finish()
        .map_err(|e| format!("failed to finalize zip {}: {e}", archive_path.display()))?;
    Ok(())
}

fn write_tar_gz_archive(
    archive_path: &Path,
    folder: &Path,
    archive_root_name: &str,
    exe_name: &str,
) -> Result<(), String> {
    let out_file = File::create(archive_path)
        .map_err(|e| format!("failed to create {}: {e}", archive_path.display()))?;
    let encoder = GzEncoder::new(out_file, Compression::default());
    let mut builder = tar::Builder::new(encoder);

    let mut dir_header = tar::Header::new_gnu();
    dir_header.set_entry_type(tar::EntryType::Directory);
    dir_header.set_size(0);
    dir_header.set_mode(0o755);
    dir_header.set_cksum();
    builder
        .append_data(&mut dir_header, archive_root_name, io::empty())
        .map_err(|e| format!("failed to append tar root dir: {e}"))?;

    let mut entries: Vec<PathBuf> = fs::read_dir(folder)
        .map_err(|e| format!("failed to read {}: {e}", folder.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    entries.sort();

    for entry in entries {
        if !entry.is_file() {
            continue;
        }
        let Some(fname) = entry.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let meta = fs::metadata(&entry)
            .map_err(|e| format!("failed to stat {}: {e}", entry.display()))?;
        let mut header = tar::Header::new_gnu();
        header.set_metadata(&meta);
        header.set_mode(if fname == exe_name { 0o755 } else { 0o644 });
        header.set_cksum();
        let arc_path = format!("{archive_root_name}/{fname}");
        let mut src = File::open(&entry)
            .map_err(|e| format!("failed to open {}: {e}", entry.display()))?;
        builder
            .append_data(&mut header, &arc_path, &mut src)
            .map_err(|e| format!("failed to write tar entry {arc_path}: {e}"))?;
    }

    let encoder = builder
        .into_inner()
        .map_err(|e| format!("failed to finalize tar {}: {e}", archive_path.display()))?;
    encoder
        .finish()
        .map_err(|e| format!("failed to finalize gzip {}: {e}", archive_path.display()))?;
    Ok(())
}

pub fn pack_cli(
    root: &Path,
    platform: Platform,
    binary: &Path,
    plugins: &Path,
    notices: &Path,
    out: &Path,
    label: &str,
) -> Result<PathBuf, String> {
    let version = validate_release_meta(root, label)?;
    if !binary.is_file() {
        return Err(format!("CLI binary not found: {}", binary.display()));
    }
    if !notices.is_file() {
        return Err(format!("Notices file not found: {}", notices.display()));
    }

    let plat_str = platform.as_str();
    let name = format!("prism-infer-cli-{version}{label}-{plat_str}");
    let exe = if platform.is_windows() {
        "prism.exe"
    } else {
        "prism"
    };
    let source = root.join("deploy/portable");
    fs::create_dir_all(out)
        .map_err(|e| format!("failed to create {}: {e}", out.display()))?;

    let archive = {
        let tmp = tempfile::tempdir()
            .map_err(|e| format!("failed to create tempdir: {e}"))?;
        let folder = tmp.path().join(&name);
        fs::create_dir_all(&folder)
            .map_err(|e| format!("failed to create {}: {e}", folder.display()))?;

        let dest_exe = folder.join(exe);
        fs::copy(binary, &dest_exe)
            .map_err(|e| format!("failed to copy {}: {e}", binary.display()))?;
        set_unix_mode(&dest_exe, 0o755)?;

        for doc in [
            "LICENSE",
            "THIRD_PARTY_NOTICES",
            "VERSION",
            "config/engine.example.toml",
        ] {
            let src_doc = root.join(doc);
            let doc_name = src_doc
                .file_name()
                .ok_or_else(|| format!("invalid doc path: {doc}"))?;
            fs::copy(&src_doc, folder.join(doc_name))
                .map_err(|e| format!("failed to copy {}: {e}", src_doc.display()))?;
        }
        fs::copy(
            root.join("config/engine.localhost.toml"),
            folder.join("engine.toml"),
        )
        .map_err(|e| format!("failed to copy config/engine.localhost.toml: {e}"))?;
        fs::copy(source.join("README.txt"), folder.join("README.txt"))
            .map_err(|e| format!("failed to copy deploy/portable/README.txt: {e}"))?;
        fs::copy(notices, folder.join("DEPENDENCIES.txt"))
            .map_err(|e| format!("failed to copy notices {}: {e}", notices.display()))?;

        let mut included = Vec::new();
        for &filename in platform.plugins() {
            let src_plugin = plugins.join(filename);
            if src_plugin.is_file() {
                let dst_plugin = folder.join(filename);
                fs::copy(&src_plugin, &dst_plugin)
                    .map_err(|e| format!("failed to copy {}: {e}", src_plugin.display()))?;
                set_unix_mode(&dst_plugin, 0o644)?;
                included.push(filename);
            }
        }

        let bundled_plugins = if included.is_empty() {
            "none".to_string()
        } else {
            included.join(", ")
        };
        let build_lines = [
            format!("Package: {name}"),
            format!("Platform: {plat_str}"),
            format!("Git SHA: {}", git_sha(root)),
            format!("Built-in backends: {}", builtin_backends(platform)),
            format!("Bundled plugins: {bundled_plugins}"),
            "Driver / OS requirements:".to_string(),
            "  - CUDA 13 plugin: NVIDIA driver >= R580 / CUDA 13.0".to_string(),
            "  - CUDA 12 plugin: NVIDIA driver >= 525.60 Linux / 527.41 Windows / CUDA 12.0".to_string(),
            "  - macOS: >= 13.0 Apple Silicon, ad-hoc unsigned (run: xattr -dr com.apple.quarantine .)".to_string(),
            "  - Linux: glibc <= 2.35".to_string(),
            "Usage: Run './prism doctor' (or 'prism.exe doctor'), './prism serve --config engine.toml', or './prism run <model> \"...\"'".to_string(),
            format!("Source: prism-infer-{version}{label}-source.tar.gz (MIT, alongside binaries)"),
            String::new(),
        ];
        fs::write(folder.join("BUILD.txt"), build_lines.join("\n"))
            .map_err(|e| format!("failed to write BUILD.txt: {e}"))?;

        if platform.is_macos() || platform.is_windows() {
            let archive_path = out.join(format!("{name}.zip"));
            write_zip_archive(&archive_path, &folder, &name, exe)?;
            archive_path
        } else {
            let archive_path = out.join(format!("{name}.tar.gz"));
            write_tar_gz_archive(&archive_path, &folder, &name, exe)?;
            archive_path
        }
    };

    write_sha256(&archive, out)?;
    println!("{}", archive.display());
    Ok(archive)
}

pub fn pack_gui(
    root: &Path,
    platform: Platform,
    bundle_dir: &Path,
    out: &Path,
    label: &str,
) -> Result<Vec<PathBuf>, String> {
    let version = validate_release_meta(root, label)?;
    if !bundle_dir.is_dir() {
        return Err(format!(
            "GUI bundle directory not found: {}",
            bundle_dir.display()
        ));
    }
    fs::create_dir_all(out)
        .map_err(|e| format!("failed to create {}: {e}", out.display()))?;

    let plat_str = platform.as_str();
    let base_name = format!("prism-infer-gui-{version}{label}-{plat_str}");
    let mut collected = Vec::new();

    for &(subdir, ends_with_pat, suffix) in platform.gui_targets() {
        let target_dir = bundle_dir.join(subdir);
        if !target_dir.is_dir() {
            continue;
        }
        let mut matches: Vec<PathBuf> = fs::read_dir(&target_dir)
            .map_err(|e| format!("failed to read {}: {e}", target_dir.display()))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.ends_with(ends_with_pat))
            })
            .collect();
        matches.sort();
        if matches.is_empty() {
            continue;
        }
        if matches.len() > 1 {
            return Err(format!(
                "Expected 1 GUI installer in {} matching *{ends_with_pat}, found {}: {matches:?}",
                target_dir.display(),
                matches.len()
            ));
        }
        let dest = out.join(format!("{base_name}{suffix}"));
        fs::copy(&matches[0], &dest)
            .map_err(|e| format!("failed to copy {}: {e}", matches[0].display()))?;
        write_sha256(&dest, out)?;
        println!("{}", dest.display());
        collected.push(dest);
    }

    if collected.is_empty() {
        return Err(format!(
            "No expected GUI installer files found in {} for {plat_str}",
            bundle_dir.display()
        ));
    }
    Ok(collected)
}

pub struct PackageArgs {
    pub platform: Platform,
    pub mode: Option<PackageMode>,
    pub binary: Option<PathBuf>,
    pub bundle_dir: Option<PathBuf>,
    pub plugins: Option<PathBuf>,
    pub notices: Option<PathBuf>,
    pub out: Option<PathBuf>,
    pub label: String,
}

pub fn run_package_release(root: &Path, args: PackageArgs) -> Result<(), String> {
    let mode = args.mode.unwrap_or_else(|| {
        if args.bundle_dir.is_some() && args.binary.is_none() {
            PackageMode::Gui
        } else {
            PackageMode::Cli
        }
    });

    let out = args.out.unwrap_or_else(|| root.join("target/packages"));
    match mode {
        PackageMode::Gui => {
            let bundle_dir = args
                .bundle_dir
                .ok_or_else(|| "--bundle-dir (or --gui-bundle-dir) is required for --mode gui".to_string())?;
            pack_gui(root, args.platform, &bundle_dir, &out, &args.label)?;
        }
        PackageMode::Cli => {
            let binary = args
                .binary
                .ok_or_else(|| "--binary is required for --mode cli".to_string())?;
            let plugins = args.plugins.unwrap_or_else(|| root.join("target/hal"));
            let notices = args
                .notices
                .unwrap_or_else(|| root.join("target/DEPENDENCIES.txt"));
            pack_cli(
                root,
                args.platform,
                &binary,
                &plugins,
                &notices,
                &out,
                &args.label,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read as _;

    fn setup_fake_repo(root: &Path) -> Result<(), String> {
        fs::create_dir_all(root.join("config")).map_err(|e| e.to_string())?;
        fs::create_dir_all(root.join("deploy/portable")).map_err(|e| e.to_string())?;
        fs::write(root.join("VERSION"), "0.1.0-alpha2\n").map_err(|e| e.to_string())?;
        fs::write(
            root.join("Cargo.toml"),
            "[workspace.package]\nversion = \"0.1.0-alpha2\"\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(root.join("LICENSE"), "MIT").map_err(|e| e.to_string())?;
        fs::write(root.join("THIRD_PARTY_NOTICES"), "NOTICES").map_err(|e| e.to_string())?;
        fs::write(root.join("config/engine.example.toml"), "# example\n")
            .map_err(|e| e.to_string())?;
        fs::write(root.join("config/engine.localhost.toml"), "# local\n")
            .map_err(|e| e.to_string())?;
        fs::write(root.join("deploy/portable/README.txt"), "readme\n")
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    #[test]
    fn test_pack_cli_zip_and_targz() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = tmp.path();
        setup_fake_repo(root)?;

        let bin = root.join("prism-bin");
        fs::write(&bin, b"fake-binary").map_err(|e| e.to_string())?;
        let notices = root.join("DEP.txt");
        fs::write(&notices, "notices\n").map_err(|e| e.to_string())?;
        let plugins = root.join("hal");
        fs::create_dir_all(&plugins).map_err(|e| e.to_string())?;
        fs::write(plugins.join("libprism_hal_vulkan.so"), b"vk").map_err(|e| e.to_string())?;

        let out = root.join("out");
        let zip_arc = pack_cli(
            root,
            Platform::MacosArm64,
            &bin,
            &plugins,
            &notices,
            &out,
            "-rc1",
        )?;
        assert!(zip_arc.is_file());
        let sha_path = out.join("prism-infer-cli-0.1.0-alpha2-rc1-macos-arm64.zip.sha256");
        let sha_txt = fs::read_to_string(&sha_path).map_err(|e| e.to_string())?;
        assert!(sha_txt.ends_with("  prism-infer-cli-0.1.0-alpha2-rc1-macos-arm64.zip\n"));
        assert!(!sha_txt.contains("\r\n"));

        {
            let zf = File::open(&zip_arc).map_err(|e| e.to_string())?;
            let mut za = zip::ZipArchive::new(zf).map_err(|e| e.to_string())?;
            let entry = za
                .by_name("prism-infer-cli-0.1.0-alpha2-rc1-macos-arm64/prism")
                .map_err(|e| e.to_string())?;
            assert_eq!(entry.unix_mode().map(|m| m & 0o777), Some(0o755));
        }

        let tgz_arc = pack_cli(
            root,
            Platform::LinuxX64,
            &bin,
            &plugins,
            &notices,
            &out,
            "",
        )?;
        assert!(tgz_arc.is_file());
        let tf = File::open(&tgz_arc).map_err(|e| e.to_string())?;
        let gz = flate2::read::GzDecoder::new(tf);
        let mut tar_arc = tar::Archive::new(gz);
        let mut found_plugin = false;
        let mut found_build = false;
        for entry in tar_arc.entries().map_err(|e| e.to_string())? {
            let mut entry = entry.map_err(|e| e.to_string())?;
            let p = entry.path().map_err(|e| e.to_string())?.to_string_lossy().to_string();
            if p.ends_with("/libprism_hal_vulkan.so") {
                found_plugin = true;
            }
            if p.ends_with("/BUILD.txt") {
                found_build = true;
                let mut s = String::new();
                entry.read_to_string(&mut s).map_err(|e| e.to_string())?;
                assert!(s.contains("Bundled plugins: libprism_hal_vulkan.so"));
            }
        }
        assert!(found_plugin);
        assert!(found_build);
        Ok(())
    }

    #[test]
    fn test_pack_gui_collects_installers() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = tmp.path();
        setup_fake_repo(root)?;

        let bundle = root.join("bundle");
        fs::create_dir_all(bundle.join("deb")).map_err(|e| e.to_string())?;
        fs::create_dir_all(bundle.join("appimage")).map_err(|e| e.to_string())?;
        fs::write(bundle.join("deb/app_0.1.0_amd64.deb"), b"deb").map_err(|e| e.to_string())?;
        fs::write(bundle.join("appimage/app_0.1.0_amd64.AppImage"), b"appimage")
            .map_err(|e| e.to_string())?;

        let out = root.join("out");
        let collected = pack_gui(root, Platform::LinuxX64, &bundle, &out, "")?;
        assert_eq!(collected.len(), 2);
        assert!(out.join("prism-infer-gui-0.1.0-alpha2-linux-x64.deb.sha256").is_file());
        assert!(out.join("prism-infer-gui-0.1.0-alpha2-linux-x64.AppImage.sha256").is_file());
        Ok(())
    }
}
