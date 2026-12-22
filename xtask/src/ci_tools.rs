use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use regex_lite::Regex;
use serde::Serialize;
use serde_json::Value;

use crate::util::{read_cargo_workspace_version, read_version};

pub struct VerifyVersionArgs {
    pub label: String,
    pub ref_type: String,
    pub ref_name: String,
    pub github_output: Option<PathBuf>,
}

fn read_package_json_version(root: &Path, rel_path: &str) -> Result<String, String> {
    let path = root.join(rel_path);
    let raw = fs::read_to_string(&path)
        .map_err(|e| format!("failed to read {rel_path}: {e}"))?;
    let parsed: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse {rel_path}: {e}"))?;
    parsed
        .get("version")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("missing or empty \"version\" in {rel_path}"))
}

fn read_cargo_package_version(root: &Path, rel_path: &str) -> Result<String, String> {
    let path = root.join(rel_path);
    let raw = fs::read_to_string(&path)
        .map_err(|e| format!("failed to read {rel_path}: {e}"))?;
    let parsed: toml::Value = toml::from_str(&raw)
        .map_err(|e| format!("failed to parse {rel_path}: {e}"))?;
    parsed
        .get("package")
        .and_then(|v| v.get("version"))
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("missing or empty [package].version in {rel_path}"))
}

pub fn verify_version(root: &Path, args: VerifyVersionArgs) -> Result<(), String> {
    let version = read_version(root)?;
    let mut mismatches = Vec::new();

    let cargo_version = read_cargo_workspace_version(root)?;
    if version != cargo_version {
        mismatches.push(format!("Cargo.toml ({cargo_version})"));
    }

    for rel_path in [
        "package.json",
        "packages/sdk/package.json",
        "apps/web/package.json",
    ] {
        let pkg_version = read_package_json_version(root, rel_path)?;
        if version != pkg_version {
            mismatches.push(format!("{rel_path} ({pkg_version})"));
        }
    }

    // Excluded standalone tooling crate shipped with crates/hal: keep aligned with VERSION.
    // Note: `xtask/Cargo.toml` is an internal build-helper crate currently pinned at `0.1.0`
    // and is intentionally not required to mirror prerelease suffixes in `VERSION`.
    let spirv_gen_manifest = "crates/hal/tools/spirv-gen/Cargo.toml";
    let spirv_gen_version = read_cargo_package_version(root, spirv_gen_manifest)?;
    if version != spirv_gen_version {
        mismatches.push(format!("{spirv_gen_manifest} ({spirv_gen_version})"));
    }

    if !mismatches.is_empty() {
        return Err(format!(
            "VERSION ({version}) disagrees with: {}",
            mismatches.join(", ")
        ));
    }

    if args.ref_type == "tag" && args.ref_name != format!("v{version}") {
        return Err(format!(
            "Git tag '{}' does not match VERSION v{version}",
            args.ref_name
        ));
    }

    let label = args.label.trim();
    validate_preview_label(label)?;

    let bundle = format!("prism-infer-{version}{label}");
    if let Some(github_output) = args.github_output
        && !github_output.as_os_str().is_empty()
    {
        let mut out = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&github_output)
            .map_err(|e| {
                format!(
                    "failed to open GITHUB_OUTPUT ({}): {e}",
                    github_output.display()
                )
            })?;
        writeln!(out, "version={version}")
            .and_then(|()| writeln!(out, "label={label}"))
            .and_then(|()| writeln!(out, "bundle={bundle}"))
            .map_err(|e| format!("failed to write GITHUB_OUTPUT: {e}"))?;
    }

    println!("Verified version={version} label='{label}' bundle={bundle}");
    Ok(())
}

pub fn validate_preview_label(label: &str) -> Result<(), String> {
    if label.is_empty() {
        return Ok(());
    }
    let Some(rest) = label.strip_prefix('-') else {
        return Err(format!(
            "Invalid prerelease label '{label}': must start with '-' followed by ASCII alphanumeric characters"
        ));
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(format!(
            "Invalid prerelease label '{label}': must start with '-' followed by ASCII alphanumeric characters"
        ));
    }
    Ok(())
}

pub fn parse_minos_from_otool(otool_output: &str) -> Result<Vec<String>, String> {
    let re = Regex::new(r"(?m)^\s*minos\s+(\S+)")
        .map_err(|e| format!("failed to compile minos regex: {e}"))?;
    Ok(re
        .captures_iter(otool_output)
        .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
        .collect())
}

pub fn verify_macos_minos_output(otool_output: &str, expected: &str) -> Result<(), String> {
    let minos = parse_minos_from_otool(otool_output)?;
    println!("Detected Mach-O minos: {minos:?}");
    if minos.as_slice() != [expected] {
        return Err(format!("Expected minos ['{expected}'], got {minos:?}"));
    }
    Ok(())
}

pub fn parse_glibc_version(raw: &str) -> Result<(u32, u32, u32), String> {
    let parts: Vec<&str> = raw.trim().split('.').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return Err(format!("invalid glibc version '{raw}'"));
    }
    let major: u32 = parts[0]
        .parse()
        .map_err(|_| format!("invalid glibc major version in '{raw}'"))?;
    let minor: u32 = parts[1]
        .parse()
        .map_err(|_| format!("invalid glibc minor version in '{raw}'"))?;
    let patch: u32 = if parts.len() == 3 {
        parts[2]
            .parse()
            .map_err(|_| format!("invalid glibc patch version in '{raw}'"))?
    } else {
        0
    };
    Ok((major, minor, patch))
}

pub fn max_glibc_from_readelf(readelf_output: &str) -> Result<(u32, u32, u32), String> {
    let re = Regex::new(r"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?")
        .map_err(|e| format!("failed to compile glibc regex: {e}"))?;
    let mut max_ver = (0u32, 0u32, 0u32);
    for cap in re.captures_iter(readelf_output) {
        let major: u32 = cap
            .get(1)
            .ok_or_else(|| "missing major match".to_string())?
            .as_str()
            .parse()
            .map_err(|e| format!("invalid GLIBC major: {e}"))?;
        let minor: u32 = cap
            .get(2)
            .ok_or_else(|| "missing minor match".to_string())?
            .as_str()
            .parse()
            .map_err(|e| format!("invalid GLIBC minor: {e}"))?;
        let patch: u32 = match cap.get(3) {
            Some(m) => m
                .as_str()
                .parse()
                .map_err(|e| format!("invalid GLIBC patch: {e}"))?,
            None => 0,
        };
        let ver = (major, minor, patch);
        if ver > max_ver {
            max_ver = ver;
        }
    }
    Ok(max_ver)
}

pub fn check_binary_abi(
    macos_minos: Option<&Path>,
    expected_minos: &str,
    linux_glibc: &[PathBuf],
    max_glibc: &str,
) -> Result<(), String> {
    if macos_minos.is_none() && linux_glibc.is_empty() {
        return Err("either --macos-minos or --linux-glibc must be provided".to_string());
    }

    if let Some(bin_path) = macos_minos {
        if !bin_path.is_file() {
            return Err(format!("Missing built artifact: {}", bin_path.display()));
        }
        let output = Command::new("otool")
            .arg("-l")
            .arg(bin_path)
            .output()
            .map_err(|e| format!("failed to run otool on {}: {e}", bin_path.display()))?;
        if !output.status.success() {
            return Err(format!(
                "otool -l {} failed with {}: {}",
                bin_path.display(),
                output.status,
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        verify_macos_minos_output(&stdout, expected_minos)?;
    }

    if !linux_glibc.is_empty() {
        let ceiling = parse_glibc_version(max_glibc)?;
        let mut files = BTreeSet::new();
        for p in linux_glibc {
            if p.is_dir() {
                let entries = fs::read_dir(p)
                    .map_err(|e| format!("failed to read directory {}: {e}", p.display()))?;
                for entry in entries {
                    let entry = entry.map_err(|e| format!("read_dir error: {e}"))?;
                    let path = entry.path();
                    if path.is_file()
                        && path.extension().and_then(|e| e.to_str()) == Some("so")
                    {
                        files.insert(path);
                    }
                }
            } else {
                if !p.is_file() {
                    return Err(format!("Missing built artifact: {}", p.display()));
                }
                files.insert(p.clone());
            }
        }
        if files.is_empty() {
            return Err("No ELF artifacts found to inspect for GLIBC ABI".to_string());
        }
        for artifact in files {
            let output = Command::new("readelf")
                .arg("-V")
                .arg(&artifact)
                .output()
                .map_err(|e| format!("failed to run readelf on {}: {e}", artifact.display()))?;
            if !output.status.success() {
                return Err(format!(
                    "readelf -V {} failed with {}: {}",
                    artifact.display(),
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                ));
            }
            let stdout = String::from_utf8_lossy(&output.stdout);
            let max_ver = max_glibc_from_readelf(&stdout)?;
            println!(
                "{}: max GLIBC_{}.{}.{}",
                artifact.display(),
                max_ver.0,
                max_ver.1,
                max_ver.2
            );
            if max_ver > ceiling {
                return Err(format!(
                    "{} exceeds GLIBC {}.{}.{} ceiling: {:?}",
                    artifact.display(),
                    ceiling.0,
                    ceiling.1,
                    ceiling.2,
                    max_ver
                ));
            }
        }
    }

    Ok(())
}

#[derive(Serialize)]
struct TauriBuildConfig {
    #[serde(rename = "beforeBuildCommand")]
    before_build_command: &'static str,
}

#[derive(Serialize)]
struct TauriBundleConfig {
    resources: BTreeMap<String, String>,
}

#[derive(Serialize)]
struct TauriGuiConfig {
    build: TauriBuildConfig,
    bundle: TauriBundleConfig,
}

pub fn write_tauri_gui_config(
    hal_glob: Option<&str>,
    sidecar: Option<&str>,
    out_path: &Path,
) -> Result<(), String> {
    let hal_opt = hal_glob.map(str::trim).filter(|s| !s.is_empty());
    let sidecar_opt = sidecar.map(str::trim).filter(|s| !s.is_empty());
    if hal_opt.is_none() && sidecar_opt.is_none() {
        return Err("at least one of --hal-glob or --sidecar must be provided".to_string());
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let mut resources = BTreeMap::new();
    if let Some(hal) = hal_opt {
        resources.insert(hal.to_string(), "hal/".to_string());
    }
    if let Some(sc) = sidecar_opt {
        let dest = if sc.contains('*') || sc.ends_with('/') || sc.ends_with('\\') {
            "sidecar/".to_string()
        } else if let Some(fname) = Path::new(sc).file_name().and_then(|n| n.to_str()) {
            format!("sidecar/{fname}")
        } else {
            "sidecar/".to_string()
        };
        resources.insert(sc.to_string(), dest);
    }
    let cfg = TauriGuiConfig {
        build: TauriBuildConfig {
            before_build_command: "",
        },
        bundle: TauriBundleConfig { resources },
    };
    let serialized =
        serde_json::to_string(&cfg).map_err(|e| format!("failed to serialize json: {e}"))?;
    fs::write(out_path, serialized)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    Ok(())
}

pub fn run_check_spirv(root: &Path) -> Result<i32, String> {
    let manifest = root.join("crates/hal/tools/spirv-gen/Cargo.toml");
    let status = Command::new("cargo")
        .args(["run", "--locked", "--manifest-path"])
        .arg(&manifest)
        .args(["--", "all", "--check"])
        .current_dir(root)
        .status()
        .map_err(|e| format!("failed to run {}: {e}", manifest.display()))?;
    Ok(status.code().unwrap_or(1))
}

pub fn extract_zip(archive: &Path, dest: &Path) -> Result<(), String> {
    if !archive.is_file() {
        return Err(format!("Zip archive not found: {}", archive.display()));
    }
    fs::create_dir_all(dest)
        .map_err(|e| format!("failed to create extract destination {}: {e}", dest.display()))?;
    let file =
        File::open(archive).map_err(|e| format!("failed to open {}: {e}", archive.display()))?;
    let mut zip_archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("failed to read zip archive {}: {e}", archive.display()))?;

    for idx in 0..zip_archive.len() {
        let mut entry = zip_archive
            .by_index(idx)
            .map_err(|e| format!("failed to read zip entry #{idx}: {e}"))?;
        let Some(rel_path) = entry.enclosed_name() else {
            let entry_name = entry
                .name()
                .map_or_else(|e| format!("<invalid-name #{idx}: {e}>"), |n| n.into_owned());
            return Err(format!("zip entry {entry_name} has unsafe path"));
        };
        let out_path = dest.join(rel_path);
        if entry.is_dir() {
            fs::create_dir_all(&out_path)
                .map_err(|e| format!("failed to create directory {}: {e}", out_path.display()))?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
            }
            let mut out_file = File::create(&out_path)
                .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
            io::copy(&mut entry, &mut out_file)
                .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;

            #[cfg(unix)]
            if let Some(mode) = entry.unix_mode() {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&out_path, fs::Permissions::from_mode(mode))
                    .map_err(|e| format!("failed to chmod {}: {e}", out_path.display()))?;
            }
        }
    }
    Ok(())
}

pub fn check_doctor_json_str(raw: &str) -> Result<String, String> {
    let report: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid doctor JSON: {e}"))?;
    let selected = report
        .get("selected_backend")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("missing or empty selected_backend in doctor report: {report}"))?;
    let backends = report
        .get("backends")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| format!("missing or empty backends array in doctor report: {report}"))?;
    let _ = backends;
    Ok(selected.to_string())
}

pub fn check_doctor_json_stdin() -> Result<(), String> {
    let mut raw = String::new();
    io::stdin()
        .read_to_string(&mut raw)
        .map_err(|e| format!("failed reading doctor JSON from stdin: {e}"))?;
    let selected = check_doctor_json_str(&raw)?;
    println!("docker doctor ok: {selected}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zip::write::SimpleFileOptions;

    #[test]
    fn test_validate_preview_label() {
        assert!(validate_preview_label("").is_ok());
        assert!(validate_preview_label("-rc1").is_ok());
        assert!(validate_preview_label("-alpha2").is_ok());
        assert!(validate_preview_label("rc1").is_err());
        assert!(validate_preview_label("-").is_err());
        assert!(validate_preview_label("-rc_1").is_err());
    }

    fn write_aligned_manifests(root: &Path, version: &str) -> Result<(), String> {
        fs::write(root.join("VERSION"), format!("{version}\n")).map_err(|e| e.to_string())?;
        fs::write(
            root.join("Cargo.toml"),
            format!("[workspace.package]\nversion = \"{version}\"\n"),
        )
        .map_err(|e| e.to_string())?;
        for rel_path in [
            "package.json",
            "packages/sdk/package.json",
            "apps/web/package.json",
        ] {
            let path = root.join(rel_path);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::write(&path, format!("{{\"version\": \"{version}\"}}\n"))
                .map_err(|e| e.to_string())?;
        }
        let spirv_manifest = root.join("crates/hal/tools/spirv-gen/Cargo.toml");
        if let Some(parent) = spirv_manifest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(
            &spirv_manifest,
            format!("[package]\nname = \"prism-spirv-gen\"\nversion = \"{version}\"\n"),
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    #[test]
    fn test_verify_version_writes_github_output() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = tmp.path();
        write_aligned_manifests(root, "0.1.0-alpha2")?;
        let gh_out = root.join("gh_output");

        verify_version(
            root,
            VerifyVersionArgs {
                label: "-rc1".to_string(),
                ref_type: "tag".to_string(),
                ref_name: "v0.1.0-alpha2".to_string(),
                github_output: Some(gh_out.clone()),
            },
        )?;
        let written = fs::read_to_string(&gh_out).map_err(|e| e.to_string())?;
        assert_eq!(
            written,
            "version=0.1.0-alpha2\nlabel=-rc1\nbundle=prism-infer-0.1.0-alpha2-rc1\n"
        );
        Ok(())
    }

    #[test]
    fn test_verify_version_detects_manifest_drift() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = tmp.path();
        write_aligned_manifests(root, "0.1.0-alpha2")?;

        fs::write(
            root.join("packages/sdk/package.json"),
            "{\"version\": \"0.1.0-alpha1\"}\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            root.join("crates/hal/tools/spirv-gen/Cargo.toml"),
            "[package]\nname = \"prism-spirv-gen\"\nversion = \"0.0.9\"\n",
        )
        .map_err(|e| e.to_string())?;

        let err = match verify_version(
            root,
            VerifyVersionArgs {
                label: String::new(),
                ref_type: String::new(),
                ref_name: String::new(),
                github_output: None,
            },
        ) {
            Ok(()) => return Err("expected mismatch error".to_string()),
            Err(e) => e,
        };
        assert!(err.contains("packages/sdk/package.json (0.1.0-alpha1)"));
        assert!(err.contains("crates/hal/tools/spirv-gen/Cargo.toml (0.0.9)"));
        Ok(())
    }

    #[test]
    fn test_verify_version_detects_missing_manifest() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = tmp.path();
        write_aligned_manifests(root, "0.1.0-alpha2")?;
        fs::remove_file(root.join("apps/web/package.json")).map_err(|e| e.to_string())?;

        let err = match verify_version(
            root,
            VerifyVersionArgs {
                label: String::new(),
                ref_type: String::new(),
                ref_name: String::new(),
                github_output: None,
            },
        ) {
            Ok(()) => return Err("expected missing manifest error".to_string()),
            Err(e) => e,
        };
        assert!(err.contains("apps/web/package.json"));
        Ok(())
    }

    #[test]
    fn test_parse_minos_from_otool() -> Result<(), String> {
        let sample = "\
Load command 9
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform 1
    minos 13.0
      sdk 15.2
";
        assert_eq!(parse_minos_from_otool(sample)?, vec!["13.0"]);
        assert!(verify_macos_minos_output(sample, "13.0").is_ok());
        assert!(verify_macos_minos_output(sample, "14.0").is_err());
        assert!(verify_macos_minos_output("no minos here", "13.0").is_err());
        Ok(())
    }

    #[test]
    fn test_max_glibc_from_readelf() -> Result<(), String> {
        let sample = "\
  0x0010:   Name: GLIBC_2.2.5  Flags: none  Version: 2
  0x0020:   Name: GLIBC_2.34  Flags: none  Version: 3
  0x0030:   Name: GLIBC_2.35  Flags: none  Version: 4
";
        assert_eq!(max_glibc_from_readelf(sample)?, (2, 35, 0));
        assert!(max_glibc_from_readelf(sample)? <= parse_glibc_version("2.35.0")?);
        let too_new = "Name: GLIBC_2.38";
        assert!(max_glibc_from_readelf(too_new)? > parse_glibc_version("2.35.0")?);
        Ok(())
    }

    #[test]
    fn test_check_doctor_json_str() -> Result<(), String> {
        let valid = r#"{"selected_backend":"cpu","backends":[{"id":"cpu","status":"available"}]}"#;
        assert_eq!(check_doctor_json_str(valid)?, "cpu");

        assert!(check_doctor_json_str(r#"{"selected_backend":"","backends":[{"id":"cpu"}]}"#).is_err());
        assert!(check_doctor_json_str(r#"{"selected_backend":"cpu","backends":[]}"#).is_err());
        assert!(check_doctor_json_str(r#"not-json"#).is_err());
        Ok(())
    }

    #[test]
    fn test_write_tauri_gui_config_and_extract_zip() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let cfg_path = tmp.path().join("nested/tauri-gui-config.json");
        write_tauri_gui_config(
            Some("../../target/hal/prism_hal_*.dll"),
            Some("../../target/gui-stage/sidecar/prism.exe"),
            &cfg_path,
        )?;
        let content = fs::read_to_string(&cfg_path).map_err(|e| e.to_string())?;
        let parsed: Value = serde_json::from_str(&content).map_err(|e| e.to_string())?;
        assert_eq!(parsed["build"]["beforeBuildCommand"], "");
        assert_eq!(
            parsed["bundle"]["resources"]["../../target/hal/prism_hal_*.dll"],
            "hal/"
        );
        assert_eq!(
            parsed["bundle"]["resources"]["../../target/gui-stage/sidecar/prism.exe"],
            "sidecar/prism.exe"
        );

        let mac_cfg_path = tmp.path().join("nested/macos-tauri-gui-config.json");
        write_tauri_gui_config(None, Some("../../target/gui-stage/sidecar/prism"), &mac_cfg_path)?;
        let mac_content = fs::read_to_string(&mac_cfg_path).map_err(|e| e.to_string())?;
        let mac_parsed: Value = serde_json::from_str(&mac_content).map_err(|e| e.to_string())?;
        assert_eq!(
            mac_parsed["bundle"]["resources"]["../../target/gui-stage/sidecar/prism"],
            "sidecar/prism"
        );
        assert!(write_tauri_gui_config(None, None, &mac_cfg_path).is_err());

        let zip_path = tmp.path().join("bundle.zip");
        {
            let f = File::create(&zip_path).map_err(|e| e.to_string())?;
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default().unix_permissions(0o755);
            zw.start_file("pkg/prism", opts).map_err(|e| e.to_string())?;
            zw.write_all(b"bin-content").map_err(|e| e.to_string())?;
            zw.finish().map_err(|e| e.to_string())?;
        }
        let dest = tmp.path().join("out");
        extract_zip(&zip_path, &dest)?;
        let extracted = fs::read(dest.join("pkg/prism")).map_err(|e| e.to_string())?;
        assert_eq!(extracted, b"bin-content");
        Ok(())
    }
}
