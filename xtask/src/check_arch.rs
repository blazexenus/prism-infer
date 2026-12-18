use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Component, Path, PathBuf};

use regex_lite::Regex;
use walkdir::WalkDir;

use crate::util::rel_display;

const PROTOCOL_FORBIDDEN_DEPS: &[&str] = &[
    "tokio",
    "tokio-stream",
    "axum",
    "reqwest",
    "libc",
    "libloading",
    "memmap2",
    "prism-hal",
    "prism-engine",
    "prism-server",
    "tower",
    "tower-http",
    "clap",
    "toml",
];

const ENGINE_FORBIDDEN_DEPS: &[&str] = &[
    "axum",
    "clap",
    "tauri",
    "tower",
    "tower-http",
    "prism-server",
];

const SERVER_LAYER_FORBIDDEN: &[(&str, &[&str])] = &[
    (
        "domain",
        &[
            "crate::app",
            "crate::infra",
            "crate::adapter",
            "axum",
            "reqwest",
        ],
    ),
    ("app", &["crate::infra", "crate::adapter", "axum"]),
    ("infra", &["crate::adapter", "axum"]),
];

fn fsd_rank(layer: &str) -> Option<u8> {
    match layer {
        "app" => Some(5),
        "routes" => Some(4),
        "widgets" => Some(3),
        "features" => Some(2),
        "entities" => Some(1),
        "shared" => Some(0),
        _ => None,
    }
}

fn is_sliced_layer(layer: &str) -> bool {
    matches!(layer, "widgets" | "features" | "entities")
}

fn collect_table_keys(doc: &toml::Value, key: &str, out: &mut BTreeSet<String>) {
    if let Some(tbl) = doc.get(key).and_then(toml::Value::as_table) {
        for k in tbl.keys() {
            out.insert(k.clone());
        }
    }
}

fn path_stays_inside_repo(root: &Path, manifest: &Path, raw_path: &str) -> bool {
    let dep_path = Path::new(raw_path);
    if dep_path.is_absolute() {
        return false;
    }
    let Some(manifest_dir) = manifest.parent() else {
        return false;
    };
    let Ok(rel_dir) = manifest_dir.strip_prefix(root) else {
        return false;
    };
    let mut depth = rel_dir
        .components()
        .filter(|c| matches!(c, Component::Normal(_)))
        .count();
    for comp in dep_path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            Component::Normal(_) => depth += 1,
            Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    true
}

fn check_dep_table_local_paths(
    root: &Path,
    manifest: &Path,
    rel: &str,
    pkg_name: &str,
    table: &toml::map::Map<String, toml::Value>,
    violations: &mut Vec<String>,
) {
    for (dep_name, spec) in table {
        let Some(path_str) = spec
            .as_table()
            .and_then(|t| t.get("path"))
            .and_then(toml::Value::as_str)
        else {
            continue;
        };
        if !dep_name.starts_with("prism-") {
            violations.push(format!(
                "{rel}: `{pkg_name}` has non-whitelisted local path dependency `{dep_name}` (`{path_str}`); only `prism-*` local crates are allowed"
            ));
        }
        if !path_stays_inside_repo(root, manifest, path_str) {
            violations.push(format!(
                "{rel}: `{pkg_name}` local path dependency `{dep_name}` (`{path_str}`) must stay inside repository root"
            ));
        }
    }
}

fn check_manifest_local_path_deps(
    root: &Path,
    manifest: &Path,
    data: &toml::Value,
    pkg_name: &str,
    violations: &mut Vec<String>,
) {
    let rel = rel_display(manifest, root);
    for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(tbl) = data.get(key).and_then(toml::Value::as_table) {
            check_dep_table_local_paths(root, manifest, &rel, pkg_name, tbl, violations);
        }
    }
    if let Some(ws_deps) = data
        .get("workspace")
        .and_then(|ws| ws.get("dependencies"))
        .and_then(toml::Value::as_table)
    {
        check_dep_table_local_paths(root, manifest, &rel, pkg_name, ws_deps, violations);
    }
    if let Some(targets) = data.get("target").and_then(toml::Value::as_table) {
        for target_val in targets.values() {
            for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
                if let Some(tbl) = target_val.get(key).and_then(toml::Value::as_table) {
                    check_dep_table_local_paths(root, manifest, &rel, pkg_name, tbl, violations);
                }
            }
        }
    }
}

pub fn check_crate_boundaries(root: &Path) -> Result<Vec<String>, String> {
    let mut violations = Vec::new();
    let crates_dir = root.join("crates");
    if !crates_dir.is_dir() {
        return Ok(vec![format!(
            "Missing crates directory: {}",
            crates_dir.display()
        )]);
    }

    let expected_dirs = ["protocol", "hal", "engine", "server"];
    let mut actual_dirs = BTreeSet::new();
    for entry in fs::read_dir(&crates_dir)
        .map_err(|e| format!("failed to read {}: {e}", crates_dir.display()))?
    {
        let entry = entry.map_err(|e| format!("read_dir error: {e}"))?;
        if entry.path().is_dir()
            && let Some(name) = entry.file_name().to_str()
        {
            actual_dirs.insert(name.to_string());
        }
    }
    let missing: Vec<&str> = expected_dirs
        .iter()
        .copied()
        .filter(|d| !actual_dirs.contains(*d))
        .collect();
    if !missing.is_empty() {
        let mut sorted = missing;
        sorted.sort_unstable();
        violations.push(format!(
            "crates/: missing expected 4-crate directories: {}",
            sorted.join(", ")
        ));
    }

    for legacy in ["prism-infer", "prism-infer-hal", "prism-infer-protocol"] {
        if crates_dir.join(legacy).exists() {
            violations.push(format!(
                "crates/{legacy}: legacy crate directory must be removed"
            ));
        }
    }

    let root_manifest = root.join("Cargo.toml");
    if root_manifest.is_file() {
        let raw = fs::read_to_string(&root_manifest)
            .map_err(|e| format!("failed to read {}: {e}", root_manifest.display()))?;
        let data: toml::Value = toml::from_str(&raw)
            .map_err(|e| format!("failed to parse {}: {e}", root_manifest.display()))?;
        check_manifest_local_path_deps(root, &root_manifest, &data, "workspace", &mut violations);
    }

    let mut manifests = Vec::new();
    for entry in fs::read_dir(&crates_dir)
        .map_err(|e| format!("failed to read {}: {e}", crates_dir.display()))?
    {
        let entry = entry.map_err(|e| format!("read_dir error: {e}"))?;
        let dir = entry.path();
        if dir.is_dir() {
            let manifest = dir.join("Cargo.toml");
            if manifest.is_file() {
                manifests.push(manifest);
            }
        }
    }
    manifests.sort();

    for manifest in manifests {
        let raw = fs::read_to_string(&manifest)
            .map_err(|e| format!("failed to read {}: {e}", manifest.display()))?;
        let data: toml::Value = toml::from_str(&raw)
            .map_err(|e| format!("failed to parse {}: {e}", manifest.display()))?;
        let fallback_name = manifest
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        let pkg_name = data
            .get("package")
            .and_then(|v| v.get("name"))
            .and_then(toml::Value::as_str)
            .unwrap_or(fallback_name);

        let mut deps = BTreeSet::new();
        collect_table_keys(&data, "dependencies", &mut deps);
        collect_table_keys(&data, "dev-dependencies", &mut deps);

        let rel = rel_display(&manifest, root);
        check_manifest_local_path_deps(root, &manifest, &data, pkg_name, &mut violations);

        if pkg_name == "prism-protocol" {
            for dep in &deps {
                if PROTOCOL_FORBIDDEN_DEPS.contains(&dep.as_str()) {
                    violations.push(format!(
                        "{rel}: `prism-protocol` must stay zero-IO (forbidden dep `{dep}`)"
                    ));
                }
            }
        }

        if pkg_name == "prism-engine" {
            for dep in &deps {
                if ENGINE_FORBIDDEN_DEPS.contains(&dep.as_str()) {
                    violations.push(format!(
                        "{rel}: `prism-engine` cannot depend on transport/CLI/server crate `{dep}`"
                    ));
                }
            }
        }

        if matches!(
            pkg_name,
            "prism-protocol" | "prism-engine" | "prism-server"
        ) {
            let unsafe_code = data
                .get("lints")
                .and_then(|v| v.get("rust"))
                .and_then(|v| v.get("unsafe_code"))
                .and_then(toml::Value::as_str);
            if unsafe_code == Some("allow") {
                violations.push(format!(
                    "{rel}: `{pkg_name}` must forbid unsafe_code (only `prism-hal` is the FFI fence)"
                ));
            }
        }
    }

    let desktop_manifest = root.join("apps/desktop/Cargo.toml");
    if !desktop_manifest.is_file() {
        violations.push("Missing desktop manifest: apps/desktop/Cargo.toml".to_string());
    } else {
        let raw = fs::read_to_string(&desktop_manifest)
            .map_err(|e| format!("failed to read {}: {e}", desktop_manifest.display()))?;
        let data: toml::Value = toml::from_str(&raw)
            .map_err(|e| format!("failed to parse {}: {e}", desktop_manifest.display()))?;
        let pkg_name = data
            .get("package")
            .and_then(|v| v.get("name"))
            .and_then(toml::Value::as_str)
            .unwrap_or("prism-desktop");

        let mut deps = BTreeSet::new();
        collect_table_keys(&data, "dependencies", &mut deps);
        collect_table_keys(&data, "dev-dependencies", &mut deps);
        collect_table_keys(&data, "build-dependencies", &mut deps);

        let rel = rel_display(&desktop_manifest, root);
        check_manifest_local_path_deps(root, &desktop_manifest, &data, pkg_name, &mut violations);

        if deps.contains("prism-hal") {
            violations.push(format!(
                "{rel}: `{pkg_name}` cannot directly depend on `prism-hal` (use `prism-engine` / `prism-server`)"
            ));
        }

        let unsafe_code = data
            .get("lints")
            .and_then(|v| v.get("rust"))
            .and_then(|v| v.get("unsafe_code"))
            .and_then(toml::Value::as_str);
        if unsafe_code == Some("allow") {
            violations.push(format!(
                "{rel}: `{pkg_name}` must forbid unsafe_code (only `crates/hal` is the FFI fence)"
            ));
        }
    }

    Ok(violations)
}

fn split_top_level_cfg_args(raw: &str) -> Vec<&str> {
    let mut args = Vec::new();
    let mut depth: usize = 0;
    let mut start = 0;
    for (idx, ch) in raw.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let part = raw[start..idx].trim();
                if !part.is_empty() {
                    args.push(part);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = raw[start..].trim();
    if !tail.is_empty() {
        args.push(tail);
    }
    args
}

pub fn is_test_only_cfg(expr: &str) -> bool {
    let cleaned = expr.trim();
    if cleaned == "test" {
        return true;
    }
    for (op, require_all) in [("all(", false), ("any(", true)] {
        if cleaned.starts_with(op) && cleaned.ends_with(')') {
            let mut depth: usize = 0;
            let mut matched_end: Option<usize> = None;
            let open_paren_byte = op.len() - 1;
            for (offset, ch) in cleaned[open_paren_byte..].char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            matched_end = Some(open_paren_byte + offset);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if matched_end == Some(cleaned.len() - 1) {
                let inner = &cleaned[op.len()..cleaned.len() - 1];
                let args = split_top_level_cfg_args(inner);
                if args.is_empty() {
                    return false;
                }
                return if require_all {
                    args.iter().all(|a| is_test_only_cfg(a))
                } else {
                    args.iter().any(|a| is_test_only_cfg(a))
                };
            }
        }
    }
    false
}

fn match_raw_string_start(chars: &[char], i: usize) -> Option<(usize, usize)> {
    let n = chars.len();
    if i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_') {
        return None;
    }
    let mut pos = i;
    if pos < n && (chars[pos] == 'b' || chars[pos] == 'c') {
        pos += 1;
    }
    if pos >= n || chars[pos] != 'r' {
        return None;
    }
    pos += 1;
    let mut hashes = 0;
    while pos < n && chars[pos] == '#' {
        hashes += 1;
        pos += 1;
    }
    if pos < n && chars[pos] == '"' {
        Some((pos, hashes))
    } else {
        None
    }
}

fn starts_with_closing_raw(chars: &[char], i: usize, hashes: usize) -> bool {
    if i >= chars.len() || chars[i] != '"' {
        return false;
    }
    if i + 1 + hashes > chars.len() {
        return false;
    }
    (0..hashes).all(|k| chars[i + 1 + k] == '#')
}

pub fn strip_rust_comments_and_literals(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;

    while i < n {
        if i + 1 < n && chars[i] == '/' && chars[i + 1] == '/' {
            out.push_str("  ");
            i += 2;
            while i < n && chars[i] != '\n' {
                out.push(' ');
                i += 1;
            }
            continue;
        }

        if i + 1 < n && chars[i] == '/' && chars[i + 1] == '*' {
            out.push_str("  ");
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if i + 1 < n && chars[i] == '/' && chars[i + 1] == '*' {
                    depth += 1;
                    out.push_str("  ");
                    i += 2;
                } else if i + 1 < n && chars[i] == '*' && chars[i + 1] == '/' {
                    depth -= 1;
                    out.push_str("  ");
                    i += 2;
                } else {
                    out.push(if chars[i] == '\n' { '\n' } else { ' ' });
                    i += 1;
                }
            }
            continue;
        }

        if let Some((quote_idx, hashes)) = match_raw_string_start(&chars, i) {
            for _ in 0..(quote_idx - i) {
                out.push(' ');
            }
            out.push('"');
            i = quote_idx + 1;
            while i < n {
                if starts_with_closing_raw(&chars, i, hashes) {
                    out.push('"');
                    for _ in 0..hashes {
                        out.push(' ');
                    }
                    i += 1 + hashes;
                    break;
                }
                out.push(if chars[i] == '\n' { '\n' } else { ' ' });
                i += 1;
            }
            continue;
        }

        let is_prefixed_str = i + 1 < n
            && (chars[i] == 'b' || chars[i] == 'c')
            && chars[i + 1] == '"'
            && (i == 0 || !(chars[i - 1].is_alphanumeric() || chars[i - 1] == '_'));
        if chars[i] == '"' || is_prefixed_str {
            if is_prefixed_str {
                out.push(' ');
                i += 1;
            }
            out.push('"');
            i += 1;
            while i < n {
                let ch = chars[i];
                if ch == '\\' {
                    if i + 1 < n && chars[i + 1] == '\n' {
                        out.push_str(" \n");
                    } else if i + 1 < n {
                        out.push_str("  ");
                    } else {
                        out.push(' ');
                    }
                    i += if i + 1 < n { 2 } else { 1 };
                    continue;
                }
                if ch == '"' {
                    out.push('"');
                    i += 1;
                    break;
                }
                out.push(if ch == '\n' { '\n' } else { ' ' });
                i += 1;
            }
            continue;
        }

        let is_byte_char = i + 1 < n
            && chars[i] == 'b'
            && chars[i + 1] == '\''
            && (i == 0 || !(chars[i - 1].is_alphanumeric() || chars[i - 1] == '_'));
        if chars[i] == '\'' || is_byte_char {
            let quote_idx = if is_byte_char { i + 1 } else { i };
            let inner_start = quote_idx + 1;
            if inner_start < n && chars[inner_start] == '\\' {
                let mut end_quote: Option<usize> = None;
                let mut j = if inner_start + 1 < n {
                    inner_start + 2
                } else {
                    n
                };
                let limit = n.min(inner_start + 14);
                while j < limit {
                    if chars[j] == '\n' {
                        break;
                    }
                    if chars[j] == '\'' {
                        end_quote = Some(j);
                        break;
                    }
                    j += 1;
                }
                if let Some(eq) = end_quote {
                    if is_byte_char {
                        out.push(' ');
                    }
                    out.push('\'');
                    for _ in 0..(eq - inner_start) {
                        out.push(' ');
                    }
                    out.push('\'');
                    i = eq + 1;
                    continue;
                }
            } else if inner_start + 1 < n
                && !matches!(chars[inner_start], '\n' | '\'' | '\\')
                && chars[inner_start + 1] == '\''
            {
                if is_byte_char {
                    out.push(' ');
                }
                out.push_str("' '");
                i = inner_start + 2;
                continue;
            }
        }

        out.push(chars[i]);
        i += 1;
    }

    out
}

pub fn iter_non_test_code_lines(raw_text: &str) -> Result<Vec<(usize, String)>, String> {
    let sanitized = strip_rust_comments_and_literals(raw_text);
    let chars: Vec<char> = sanitized.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(sanitized.len());
    let mut pending_cfg_test = false;
    let mut in_cfg_test = false;
    let mut cfg_depth: isize = 0;
    let mut i = 0;
    let cfg_re =
        Regex::new(r"(?s)^cfg\s*\((.*)\)$").map_err(|e| format!("cfg regex error: {e}"))?;

    let append_blanks = |out: &mut String, slice: &[char]| {
        for &ch in slice {
            out.push(if ch == '\n' { '\n' } else { ' ' });
        }
    };

    while i < n {
        if in_cfg_test {
            let ch = chars[i];
            if ch == '{' {
                cfg_depth += 1;
            } else if ch == '}' {
                cfg_depth -= 1;
                if cfg_depth <= 0 {
                    in_cfg_test = false;
                }
            }
            out.push(if ch == '\n' { '\n' } else { ' ' });
            i += 1;
            continue;
        }

        if i + 1 < n && chars[i] == '#' && chars[i + 1] == '[' {
            let mut bracket_depth = 1usize;
            let mut j = i + 2;
            while j < n && bracket_depth > 0 {
                if chars[j] == '[' {
                    bracket_depth += 1;
                } else if chars[j] == ']' {
                    bracket_depth -= 1;
                }
                j += 1;
            }
            if bracket_depth == 0 {
                let attr_inner: String = chars[i + 2..j - 1].iter().collect();
                let trimmed = attr_inner.trim();
                if let Some(cap) = cfg_re.captures(trimmed)
                    && let Some(arg) = cap.get(1)
                    && is_test_only_cfg(arg.as_str())
                {
                    pending_cfg_test = true;
                    append_blanks(&mut out, &chars[i..j]);
                    i = j;
                    continue;
                }
                if pending_cfg_test {
                    append_blanks(&mut out, &chars[i..j]);
                    i = j;
                    continue;
                }
                for &ch in &chars[i..j] {
                    out.push(ch);
                }
                i = j;
                continue;
            }
        }

        if pending_cfg_test {
            let ch = chars[i];
            out.push(if ch == '\n' { '\n' } else { ' ' });
            if ch == '{' {
                in_cfg_test = true;
                pending_cfg_test = false;
                cfg_depth = 1;
            } else if ch == ';' {
                pending_cfg_test = false;
            }
            i += 1;
            continue;
        }

        out.push(chars[i]);
        i += 1;
    }

    Ok(out
        .lines()
        .enumerate()
        .map(|(idx, line)| (idx + 1, line.to_string()))
        .collect())
}

fn sorted_files_with_ext(dir: &Path, predicate: impl Fn(&Path) -> bool) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in WalkDir::new(dir).into_iter().filter_map(Result::ok) {
        if entry.file_type().is_file() && predicate(entry.path()) {
            files.push(entry.into_path());
        }
    }
    files.sort();
    files
}

pub fn check_unsafe_boundaries(root: &Path) -> Result<Vec<String>, String> {
    let mut violations = Vec::new();
    let unsafe_re = Regex::new(r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b|extern\b)")
        .map_err(|e| format!("unsafe regex error: {e}"))?;

    let safe_crates: [(&str, &[&str]); 4] = [
        ("crates/protocol/src", &["lib.rs"]),
        ("crates/engine/src", &["lib.rs"]),
        ("crates/server/src", &["lib.rs", "main.rs"]),
        ("apps/desktop/src", &["lib.rs", "main.rs"]),
    ];

    for (rel_dir, entry_files) in safe_crates {
        let src_dir = root.join(rel_dir);
        if !src_dir.is_dir() {
            violations.push(format!(
                "Missing safe crate src directory: {}",
                rel_display(&src_dir, root)
            ));
            continue;
        }
        for entry in entry_files {
            let ep = src_dir.join(entry);
            if !ep.is_file() {
                violations.push(format!(
                    "Missing crate root file: {}",
                    rel_display(&ep, root)
                ));
            } else {
                let text = fs::read_to_string(&ep)
                    .map_err(|e| format!("failed to read {}: {e}", ep.display()))?;
                if !text.contains("#![forbid(unsafe_code)]") {
                    violations.push(format!(
                        "{}: missing `#![forbid(unsafe_code)]`",
                        rel_display(&ep, root)
                    ));
                }
            }
        }

        let rs_files = sorted_files_with_ext(&src_dir, |p| {
            p.extension().and_then(|e| e.to_str()) == Some("rs")
        });
        for rs_file in rs_files {
            let text = fs::read_to_string(&rs_file)
                .map_err(|e| format!("failed to read {}: {e}", rs_file.display()))?;
            for (lineno, code) in iter_non_test_code_lines(&text)? {
                if code.contains("#![forbid(unsafe_code)]") {
                    continue;
                }
                if unsafe_re.is_match(&code) {
                    violations.push(format!(
                        "{}:{lineno}: unsafe code is forbidden outside `crates/hal`",
                        rel_display(&rs_file, root)
                    ));
                }
            }
        }
    }

    Ok(violations)
}

pub fn check_server_layers(root: &Path) -> Result<Vec<String>, String> {
    let mut violations = Vec::new();
    let server_src = root.join("crates/server/src");
    if !server_src.is_dir() {
        return Ok(vec![format!(
            "Missing server src directory: {}",
            rel_display(&server_src, root)
        )]);
    }

    let mut compiled_patterns: HashMap<&str, Vec<(&str, Regex)>> = HashMap::new();
    for (layer, tokens) in SERVER_LAYER_FORBIDDEN {
        let mut list = Vec::new();
        for token in *tokens {
            let pat = format!(r"\b{}\b", regex_lite::escape(token));
            let re = Regex::new(&pat).map_err(|e| format!("layer regex error: {e}"))?;
            list.push((*token, re));
        }
        compiled_patterns.insert(*layer, list);
    }

    let rs_files = sorted_files_with_ext(&server_src, |p| {
        p.extension().and_then(|e| e.to_str()) == Some("rs")
    });
    for rs_file in rs_files {
        let Ok(rel) = rs_file.strip_prefix(&server_src) else {
            continue;
        };
        let parts: Vec<String> = rel
            .components()
            .filter_map(|c| match c {
                Component::Normal(s) => Some(s.to_string_lossy().to_string()),
                _ => None,
            })
            .collect();
        if parts.len() < 2 {
            continue;
        }
        let layer = parts[0].as_str();
        let Some(patterns) = compiled_patterns.get(layer) else {
            continue;
        };
        let text = fs::read_to_string(&rs_file)
            .map_err(|e| format!("failed to read {}: {e}", rs_file.display()))?;
        for (lineno, code) in iter_non_test_code_lines(&text)? {
            for (token, re) in patterns {
                if re.is_match(&code) {
                    violations.push(format!(
                        "{}:{lineno}: server layer `{layer}` cannot reference `{token}`",
                        rel_display(&rs_file, root)
                    ));
                }
            }
        }
    }

    Ok(violations)
}

fn normalize_lexical_path(base: &Path, spec: &str) -> PathBuf {
    let mut stack: Vec<Component<'_>> = base.components().collect();
    for seg in spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(last) = stack.last()
                    && matches!(last, Component::Normal(_))
                {
                    stack.pop();
                }
            }
            other => stack.push(Component::Normal(std::ffi::OsStr::new(other))),
        }
    }
    stack.iter().collect()
}

pub fn resolve_web_import(
    web_src_canon: &Path,
    file_path: &Path,
    spec: &str,
) -> Option<(String, Option<String>, Option<String>)> {
    let parts: Vec<String> = if let Some(rest) = spec.strip_prefix("@/") {
        rest.split('/')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    } else if spec.starts_with('.') {
        let parent = file_path.parent()?;
        let parent_canon = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        let resolved = normalize_lexical_path(&parent_canon, spec);
        let rel = resolved.strip_prefix(web_src_canon).ok()?;
        rel.components()
            .filter_map(|c| match c {
                Component::Normal(s) => Some(s.to_string_lossy().to_string()),
                _ => None,
            })
            .collect()
    } else {
        return None;
    };

    let layer = parts.first()?.as_str();
    fsd_rank(layer)?;

    let slice_name = if is_sliced_layer(layer) && parts.len() >= 2 {
        Some(parts[1].clone())
    } else {
        None
    };
    let subpath = if is_sliced_layer(layer) && parts.len() >= 3 {
        Some(parts[2..].join("/"))
    } else {
        None
    };
    Some((layer.to_string(), slice_name, subpath))
}

pub fn check_web_fsd(root: &Path) -> Result<Vec<String>, String> {
    let mut violations = Vec::new();
    let web_src = root.join("apps/web/src");
    if !web_src.is_dir() {
        return Ok(vec![format!(
            "Missing Web source directory: {}",
            web_src.display()
        )]);
    }
    let web_src_canon = fs::canonicalize(&web_src).unwrap_or_else(|_| web_src.clone());

    let ts_import_re = Regex::new(
        r#"(?:import|export)\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']|import\s*\(\s*["']([^"']+)["']\s*\)"#,
    )
    .map_err(|e| format!("ts import regex error: {e}"))?;

    let ts_files = sorted_files_with_ext(&web_src, |p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .and_then(|name| name.rsplit_once('.'))
            .is_some_and(|(stem, ext)| !stem.is_empty() && ext.starts_with("ts"))
    });

    for ts_file in ts_files {
        let Ok(rel) = ts_file.strip_prefix(&web_src) else {
            continue;
        };
        let parts: Vec<String> = rel
            .components()
            .filter_map(|c| match c {
                Component::Normal(s) => Some(s.to_string_lossy().to_string()),
                _ => None,
            })
            .collect();
        if parts.is_empty() {
            continue;
        }
        let src_layer = parts[0].as_str();
        let Some(src_rank) = fsd_rank(src_layer) else {
            continue;
        };
        let src_slice = if is_sliced_layer(src_layer) && parts.len() >= 2 {
            Some(parts[1].as_str())
        } else {
            None
        };

        let content = fs::read_to_string(&ts_file)
            .map_err(|e| format!("failed to read {}: {e}", ts_file.display()))?;
        let rel_label = rel_display(&ts_file, root);

        for cap in ts_import_re.captures_iter(&content) {
            let spec_match = cap.get(1).or_else(|| cap.get(2));
            let Some(m) = spec_match else {
                continue;
            };
            let spec = m.as_str();
            if spec.is_empty() {
                continue;
            }
            let Some((tgt_layer, tgt_slice, tgt_subpath)) =
                resolve_web_import(&web_src_canon, &ts_file, spec)
            else {
                continue;
            };

            let whole_match = cap
                .get(0)
                .ok_or_else(|| "missing regex group 0".to_string())?;
            let lineno = content[..whole_match.start()]
                .bytes()
                .filter(|&b| b == b'\n')
                .count()
                + 1;

            let Some(tgt_rank) = fsd_rank(&tgt_layer) else {
                continue;
            };

            if tgt_rank > src_rank {
                violations.push(format!(
                    "{rel_label}:{lineno}: FSD upward import `{src_layer}` -> `{tgt_layer}` (`{spec}`)"
                ));
                continue;
            }

            if src_layer == "features"
                && tgt_layer == "features"
                && src_slice != tgt_slice.as_deref()
            {
                let s_slice = src_slice.unwrap_or("None");
                let t_slice = tgt_slice.as_deref().unwrap_or("None");
                violations.push(format!(
                    "{rel_label}:{lineno}: FSD cross-slice import inside `features` (`{s_slice}` -> `{t_slice}`)"
                ));
                continue;
            }

            if is_sliced_layer(&tgt_layer)
                && let Some(sub) = tgt_subpath
                && !matches!(sub.as_str(), "index" | "index.ts" | "index.tsx")
            {
                let same_slice =
                    src_layer == tgt_layer && src_slice == tgt_slice.as_deref();
                if !same_slice {
                    let t_slice = tgt_slice.as_deref().unwrap_or("None");
                    violations.push(format!(
                        "{rel_label}:{lineno}: FSD deep import bypasses slice public API `{tgt_layer}/{t_slice}/index.ts` (`{spec}`)"
                    ));
                }
            }
        }
    }

    Ok(violations)
}

pub fn run_check_arch(root: &Path) -> Result<i32, String> {
    let mut violations = Vec::new();
    violations.extend(check_crate_boundaries(root)?);
    violations.extend(check_unsafe_boundaries(root)?);
    violations.extend(check_server_layers(root)?);
    violations.extend(check_web_fsd(root)?);

    if !violations.is_empty() {
        println!("prism-infer architecture boundary check FAILED:");
        for item in violations {
            println!("  - {item}");
        }
        return Ok(1);
    }

    println!(
        "prism-infer architecture boundary check OK (4-crate boundaries + desktop shell + server 4-layer hexagonal + Web FSD 5-layer)"
    );
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_test_only_cfg() {
        assert!(is_test_only_cfg("test"));
        assert!(is_test_only_cfg("all(test, unix)"));
        assert!(is_test_only_cfg("all(unix, any(test))"));
        assert!(!is_test_only_cfg("any(test, feature = \"bench\")"));
        assert!(is_test_only_cfg("any(test, all(test, unix))"));
        assert!(!is_test_only_cfg("unix"));
    }

    #[test]
    fn test_strip_rust_comments_and_literals() {
        let src = r####"
// unsafe { comment }
/* nested /* unsafe fn foo() {} */ still comment */
let s = "unsafe { string }\n";
let r = r#"unsafe fn raw() {}"#;
let br = br##"unsafe extern "C""##;
let c = '\'';
let life: &'static str = "ok";
unsafe fn real_bad() {}
"####;
        let stripped = strip_rust_comments_and_literals(src);
        assert!(!stripped.contains("comment"));
        assert!(!stripped.contains("raw()"));
        assert!(!stripped.contains("extern"));
        assert!(stripped.contains("&'static str"));
        assert!(stripped.contains("unsafe fn real_bad() {}"));
        assert_eq!(src.lines().count(), stripped.lines().count());
    }

    #[test]
    fn test_iter_non_test_code_lines_skips_cfg_test() -> Result<(), String> {
        let src = r#"
fn prod_ok() {}

#[cfg(test)]
mod tests {
    #[test]
    fn t() {
        unsafe { let _ = 1; }
    }
}

#[cfg(all(test, unix))]
unsafe fn test_helper() {}

#[cfg(any(test, feature = "bench"))]
unsafe fn also_non_test() {}
"#;
        let lines = iter_non_test_code_lines(src)?;
        let joined: String = lines
            .iter()
            .map(|(_, l)| l.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("fn prod_ok() {}"));
        assert!(!joined.contains("let _ = 1"));
        assert!(!joined.contains("test_helper"));
        assert!(joined.contains("also_non_test"));
        Ok(())
    }

    #[test]
    fn test_check_arch_detects_violations() -> Result<(), String> {
        let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
        let root = tmp.path();
        for d in ["protocol", "hal", "engine", "server"] {
            fs::create_dir_all(root.join("crates").join(d).join("src"))
                .map_err(|e| e.to_string())?;
        }
        fs::create_dir_all(root.join("apps/desktop/src")).map_err(|e| e.to_string())?;
        fs::create_dir_all(root.join("apps/web/src/shared")).map_err(|e| e.to_string())?;
        fs::create_dir_all(root.join("apps/web/src/features/a")).map_err(|e| e.to_string())?;
        fs::create_dir_all(root.join("apps/web/src/features/b")).map_err(|e| e.to_string())?;

        fs::write(
            root.join("Cargo.toml"),
            "[workspace]\n[workspace.dependencies]\nprism-protocol = { path = \"crates/protocol\" }\nvendor-ext = { path = \"../vendor-ext\" }\n",
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            root.join("crates/protocol/Cargo.toml"),
            "[package]\nname = \"prism-protocol\"\n[dependencies]\ntokio = \"1\"\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            root.join("crates/protocol/src/lib.rs"),
            "#![forbid(unsafe_code)]\n",
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            root.join("crates/hal/Cargo.toml"),
            "[package]\nname = \"prism-hal\"\n",
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            root.join("crates/engine/Cargo.toml"),
            "[package]\nname = \"prism-engine\"\n[dependencies]\naxum = \"0.8\"\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            root.join("crates/engine/src/lib.rs"),
            "#![forbid(unsafe_code)]\npub unsafe fn bad() {}\n",
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            root.join("crates/server/Cargo.toml"),
            "[package]\nname = \"prism-server\"\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            root.join("crates/server/src/lib.rs"),
            "#![forbid(unsafe_code)]\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            root.join("crates/server/src/main.rs"),
            "#![forbid(unsafe_code)]\n",
        )
        .map_err(|e| e.to_string())?;
        fs::create_dir_all(root.join("crates/server/src/domain")).map_err(|e| e.to_string())?;
        fs::write(
            root.join("crates/server/src/domain/mod.rs"),
            "use crate::adapter::x;\n",
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            root.join("apps/desktop/Cargo.toml"),
            "[package]\nname = \"prism-desktop\"\n[dependencies]\nprism-protocol = { path = \"../../crates/protocol\" }\nprism-hal = { path = \"../../crates/hal\" }\nprism-outside = { path = \"../../../prism-outside\" }\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            root.join("apps/desktop/src/lib.rs"),
            "#![forbid(unsafe_code)]\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            root.join("apps/desktop/src/main.rs"),
            "#![forbid(unsafe_code)]\n",
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            root.join("apps/web/src/shared/foo.ts"),
            "import { x } from '../features/a';\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            root.join("apps/web/src/features/a/useA.ts"),
            "import { b } from '@/features/b/secret';\n",
        )
        .map_err(|e| e.to_string())?;

        let crate_v = check_crate_boundaries(root)?;
        assert!(crate_v.iter().any(|v| v.contains("non-whitelisted local path dependency `vendor-ext`")));
        assert!(crate_v.iter().any(|v| v.contains("`vendor-ext` (`../vendor-ext`) must stay inside repository root")));
        assert!(crate_v.iter().any(|v| v.contains("`prism-outside` (`../../../prism-outside`) must stay inside repository root")));
        assert!(!crate_v.iter().any(|v| v.contains("`prism-protocol` (`../../crates/protocol`)")));
        assert!(crate_v.iter().any(|v| v.contains("forbidden dep `tokio`")));
        assert!(crate_v.iter().any(|v| v.contains("cannot depend on transport/CLI/server crate `axum`")));
        assert!(crate_v.iter().any(|v| v.contains("cannot directly depend on `prism-hal`")));

        let unsafe_v = check_unsafe_boundaries(root)?;
        assert!(unsafe_v.iter().any(|v| v.contains("unsafe code is forbidden")));

        let layer_v = check_server_layers(root)?;
        assert!(layer_v.iter().any(|v| v.contains("server layer `domain` cannot reference `crate::adapter`")));

        let fsd_v = check_web_fsd(root)?;
        assert!(fsd_v.iter().any(|v| v.contains("FSD upward import `shared` -> `features`")));
        assert!(fsd_v.iter().any(|v| v.contains("FSD cross-slice import inside `features`")));
        Ok(())
    }
}
