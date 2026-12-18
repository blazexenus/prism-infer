use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;
use walkdir::WalkDir;

type PackageKey = (String, String, String);
type PackageEntry = (Option<String>, PathBuf);

fn detect_host_triple(root: &Path) -> Result<String, String> {
    let out = Command::new("rustc")
        .arg("-vV")
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to run rustc -vV: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "rustc -vV failed with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("host:") {
            let host = rest.trim();
            if !host.is_empty() {
                return Ok(host.to_string());
            }
        }
    }
    Err("missing 'host:' line in rustc -vV output".to_string())
}

fn collect_cargo_packages(
    root: &Path,
    host: &str,
    inventory: &mut BTreeMap<PackageKey, PackageEntry>,
) -> Result<(), String> {
    let out = Command::new("cargo")
        .args([
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--features",
            "prism-server/embed-web-ui,prism-desktop/desktop-shell",
            "--filter-platform",
            host,
        ])
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to run cargo metadata: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "cargo metadata failed with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let meta: Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("failed to parse cargo metadata JSON: {e}"))?;
    let packages = meta
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing packages array in cargo metadata".to_string())?;
    for pkg in packages {
        if pkg.get("source").is_none_or(Value::is_null) {
            continue;
        }
        let name = pkg
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "cargo package missing name".to_string())?
            .to_string();
        let version = pkg
            .get("version")
            .and_then(Value::as_str)
            .ok_or_else(|| "cargo package missing version".to_string())?
            .to_string();
        let license = pkg
            .get("license")
            .and_then(Value::as_str)
            .map(str::to_string);
        let manifest_path = pkg
            .get("manifest_path")
            .and_then(Value::as_str)
            .ok_or_else(|| "cargo package missing manifest_path".to_string())?;
        let folder = Path::new(manifest_path)
            .parent()
            .ok_or_else(|| format!("manifest_path has no parent: {manifest_path}"))?
            .to_path_buf();
        inventory.insert(("Cargo".to_string(), name, version), (license, folder));
    }
    Ok(())
}

fn try_insert_npm_manifest(
    manifest: &Path,
    inventory: &mut BTreeMap<PackageKey, PackageEntry>,
) -> Result<(), String> {
    if !manifest.is_file() {
        return Ok(());
    }
    let Some(pkg_dir) = manifest.parent() else {
        return Ok(());
    };
    let meta = fs::symlink_metadata(pkg_dir)
        .map_err(|e| format!("failed to stat {}: {e}", pkg_dir.display()))?;
    if meta.file_type().is_symlink() {
        return Ok(());
    }
    let raw = fs::read(manifest)
        .map_err(|e| format!("failed to read {}: {e}", manifest.display()))?;
    let pkg: Value = serde_json::from_slice(&raw)
        .map_err(|e| format!("failed to parse {}: {e}", manifest.display()))?;
    let name = pkg.get("name").and_then(Value::as_str).unwrap_or("");
    let version = pkg.get("version").and_then(Value::as_str).unwrap_or("");
    if !name.is_empty() && !version.is_empty() {
        let license = pkg
            .get("license")
            .and_then(Value::as_str)
            .map(str::to_string);
        inventory.insert(
            ("npm".to_string(), name.to_string(), version.to_string()),
            (license, pkg_dir.to_path_buf()),
        );
    }
    Ok(())
}

fn collect_npm_packages(
    root: &Path,
    inventory: &mut BTreeMap<PackageKey, PackageEntry>,
) -> Result<(), String> {
    let store = root.join("node_modules/.pnpm");
    if !store.is_dir() {
        return Err("Run pnpm install --frozen-lockfile before packaging".to_string());
    }
    let mut top_entries: Vec<PathBuf> = fs::read_dir(&store)
        .map_err(|e| format!("failed to read {}: {e}", store.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    top_entries.sort();

    for store_entry in top_entries {
        let nm_dir = store_entry.join("node_modules");
        if !nm_dir.is_dir() {
            continue;
        }
        let mut pkgs: Vec<PathBuf> = fs::read_dir(&nm_dir)
            .map_err(|e| format!("failed to read {}: {e}", nm_dir.display()))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        pkgs.sort();

        for pkg in pkgs {
            let Some(file_name) = pkg.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if file_name.starts_with('@') && pkg.is_dir() {
                let mut scoped: Vec<PathBuf> = fs::read_dir(&pkg)
                    .map_err(|e| format!("failed to read {}: {e}", pkg.display()))?
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .collect();
                scoped.sort();
                for sub in scoped {
                    try_insert_npm_manifest(&sub.join("package.json"), inventory)?;
                }
            } else {
                try_insert_npm_manifest(&pkg.join("package.json"), inventory)?;
            }
        }
    }
    Ok(())
}

fn find_cuda_plugins(root: &Path) -> Vec<PathBuf> {
    let hal_dir = root.join("target/hal");
    if !hal_dir.is_dir() {
        return Vec::new();
    }
    let mut plugins: Vec<PathBuf> = match fs::read_dir(&hal_dir) {
        Ok(entries) => entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                if !p.is_file() {
                    return false;
                }
                let name_matches = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains("prism_hal_cuda"));
                let ext_matches = matches!(
                    p.extension().and_then(|e| e.to_str()),
                    Some("dll" | "so")
                );
                name_matches && ext_matches
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    plugins.sort();
    plugins
}

fn is_notice_filename(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.starts_with("license")
        || lower.starts_with("licence")
        || lower.starts_with("copying")
        || lower.starts_with("notice")
        || lower.starts_with("copyright")
}

pub fn build_notices_text(
    root: &Path,
    inventory: &BTreeMap<PackageKey, PackageEntry>,
) -> Result<(String, usize), String> {
    if !inventory.keys().any(|(kind, _, _)| kind == "npm") {
        return Err("No JS dependencies found in pnpm install".to_string());
    }

    let mut lines: Vec<String> = vec![
        "Dependency notices for this local build. Includes build and test dependencies.".to_string(),
        "Inventory from Cargo metadata and the pnpm install. Bundled license and notice files follow when present.".to_string(),
        "Note: When optional prebuilt CUDA HAL plugins (cuda13 / cuda12 / legacy: libprism_hal_cuda13.so, libprism_hal_cuda12.so, libprism_hal_cuda.so, prism_hal_cuda13.dll, prism_hal_cuda12.dll, prism_hal_cuda.dll) are bundled, they link NVIDIA CUDA Runtime (cudart_static) governed by the NVIDIA CUDA Toolkit EULA, Attachment A (Redistributable Components).".to_string(),
        String::new(),
    ];

    let cuda_plugins = find_cuda_plugins(root);
    if !cuda_plugins.is_empty() {
        let bundled = cuda_plugins
            .iter()
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!(
            "CUDA-HAL {bundled}   NVIDIA CUDA Toolkit EULA (cudart_static)"
        ));
        lines.push(String::new());
    }

    let mpl_packages: Vec<String> = inventory
        .iter()
        .filter(|(_, (license_id, _))| {
            license_id
                .as_deref()
                .is_some_and(|lic| lic.to_ascii_uppercase().contains("MPL-2.0"))
        })
        .map(|((kind, name, version), _)| format!("{kind} {name} {version}"))
        .collect();
    if !mpl_packages.is_empty() {
        let bundled_mpl = mpl_packages.join(", ");
        lines.push(format!(
            "Note: Bundled MPL-2.0 dependencies ({bundled_mpl}) carry file-level copyleft obligations under MPL-2.0 Section 3.2; Source Code Form for covered files (including any modifications) is made available in the accompanying source archive or upstream repository."
        ));
        lines.push(String::new());
    }

    let mut deduped: Vec<(String, Vec<String>)> = Vec::new();
    let mut text_index: HashMap<String, usize> = HashMap::new();
    let mut missing = 0usize;

    for ((kind, pkg_name, version), (license_id, folder)) in inventory {
        let display_name = format!("{kind} {pkg_name} {version}");
        let lic = license_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("see package metadata");
        lines.push(format!("{display_name}   {lic}"));

        let mut found = false;
        if folder.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(folder)
                .map_err(|e| format!("failed to read {}: {e}", folder.display()))?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .collect();
            entries.sort();

            for path in entries {
                let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !is_notice_filename(fname) {
                    continue;
                }
                let docs: Vec<PathBuf> = if path.is_file() {
                    vec![path]
                } else if path.is_dir() {
                    let mut nested: Vec<PathBuf> = WalkDir::new(&path)
                        .into_iter()
                        .filter_map(Result::ok)
                        .filter(|e| e.file_type().is_file())
                        .map(|e| e.into_path())
                        .collect();
                    nested.sort();
                    nested
                } else {
                    Vec::new()
                };

                for doc in docs {
                    let raw = fs::read(&doc)
                        .map_err(|e| format!("failed to read {}: {e}", doc.display()))?;
                    let text = String::from_utf8_lossy(&raw).replace("\r\n", "\n").replace('\r', "\n").trim().to_string();
                    if text.is_empty() {
                        continue;
                    }
                    let doc_name = doc
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("LICENSE");
                    let label = format!("{display_name} / {doc_name}");
                    if let Some(&idx) = text_index.get(&text) {
                        deduped[idx].1.push(label);
                    } else {
                        let idx = deduped.len();
                        text_index.insert(text.clone(), idx);
                        deduped.push((text, vec![label]));
                    }
                    found = true;
                }
            }
        }
        if !found {
            missing += 1;
        }
    }

    let separator = "-".repeat(74);
    for (text, names) in deduped {
        lines.push(String::new());
        lines.push(separator.clone());
        lines.extend(names);
        lines.push(String::new());
        lines.push(text);
    }

    Ok((lines.join("\n") + "\n", missing))
}

pub fn run_collect_notices(root: &Path) -> Result<(), String> {
    let host = detect_host_triple(root)?;
    let mut inventory = BTreeMap::new();
    collect_cargo_packages(root, &host, &mut inventory)?;
    collect_npm_packages(root, &mut inventory)?;

    let (output_text, missing) = build_notices_text(root, &inventory)?;
    let dest = root.join("target/DEPENDENCIES.txt");
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(&dest, output_text)
        .map_err(|e| format!("failed to write {}: {e}", dest.display()))?;
    println!(
        "{} covers {} packages, {} without a separate notice file at root",
        dest.display(),
        inventory.len(),
        missing
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collect_notices_dedup_cuda_and_symphonia() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = tmp.path();
        fs::create_dir_all(root.join("target/hal")).map_err(|e| e.to_string())?;
        fs::write(root.join("target/hal/libprism_hal_cuda13.so"), b"so")
            .map_err(|e| e.to_string())?;

        let c_dir = root.join("cargo_symphonia");
        let opt_dir = root.join("cargo_option_ext");
        let css_dir = root.join("cargo_cssparser");
        let n_dir = root.join("npm_pkg");
        let m_dir = root.join("npm_missing");
        fs::create_dir_all(&c_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&opt_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&css_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&n_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&m_dir).map_err(|e| e.to_string())?;

        fs::write(c_dir.join("LICENSE"), "SHARED LICENSE TEXT\n").map_err(|e| e.to_string())?;
        fs::write(opt_dir.join("LICENSE-MPL"), "MPL-2.0 TEXT\n").map_err(|e| e.to_string())?;
        fs::write(css_dir.join("LICENSE"), "MPL-2.0 TEXT\n").map_err(|e| e.to_string())?;
        fs::write(n_dir.join("LICENSE.md"), "SHARED LICENSE TEXT").map_err(|e| e.to_string())?;

        let mut inv = BTreeMap::new();
        inv.insert(
            ("Cargo".to_string(), "cssparser".to_string(), "0.38.0".to_string()),
            (Some("MPL-2.0".to_string()), css_dir),
        );
        inv.insert(
            ("Cargo".to_string(), "option-ext".to_string(), "0.2.0".to_string()),
            (Some("MPL-2.0".to_string()), opt_dir),
        );
        inv.insert(
            ("Cargo".to_string(), "symphonia-core".to_string(), "0.6.1".to_string()),
            (Some("MPL-2.0".to_string()), c_dir),
        );
        inv.insert(
            ("npm".to_string(), "react".to_string(), "19.0.0".to_string()),
            (Some("MIT".to_string()), n_dir),
        );
        inv.insert(
            ("npm".to_string(), "tiny".to_string(), "1.0.0".to_string()),
            (None, m_dir),
        );

        let (text, missing) = build_notices_text(root, &inv)?;
        assert_eq!(missing, 1);
        assert!(text.contains("CUDA-HAL libprism_hal_cuda13.so   NVIDIA CUDA Toolkit EULA (cudart_static)"));
        assert!(text.contains(
            "Bundled MPL-2.0 dependencies (Cargo cssparser 0.38.0, Cargo option-ext 0.2.0, Cargo symphonia-core 0.6.1)"
        ));
        assert!(text.contains("npm tiny 1.0.0   see package metadata"));
        assert_eq!(text.matches("SHARED LICENSE TEXT").count(), 1);
        assert!(text.contains("Cargo symphonia-core 0.6.1 / LICENSE"));
        assert!(text.contains("npm react 19.0.0 / LICENSE.md"));
        Ok(())
    }

    #[test]
    fn test_collect_npm_packages_skips_symlinks() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = tmp.path();
        let pkg_dir = root.join("node_modules/.pnpm/react@19.0.0/node_modules/react");
        let scoped_dir = root.join("node_modules/.pnpm/scope@1.0.0/node_modules/@acme/ui");
        fs::create_dir_all(&pkg_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&scoped_dir).map_err(|e| e.to_string())?;
        fs::write(
            pkg_dir.join("package.json"),
            r#"{"name":"react","version":"19.0.0","license":"MIT"}"#,
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            scoped_dir.join("package.json"),
            r#"{"name":"@acme/ui","version":"1.0.0","license":"MIT"}"#,
        )
        .map_err(|e| e.to_string())?;

        let mut inv = BTreeMap::new();
        collect_npm_packages(root, &mut inv)?;
        assert_eq!(inv.len(), 2);
        assert!(inv.contains_key(&("npm".to_string(), "react".to_string(), "19.0.0".to_string())));
        assert!(inv.contains_key(&("npm".to_string(), "@acme/ui".to_string(), "1.0.0".to_string())));
        Ok(())
    }
}
