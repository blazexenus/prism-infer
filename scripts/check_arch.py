#!/usr/bin/env python3
"""Architecture boundary checker for standalone `prism-infer` 4-crate workspace + Web FSD.

Uses Python 3 standard library only.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATES_DIR = ROOT / "crates"

PROTOCOL_FORBIDDEN_DEPS = {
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
}

ENGINE_FORBIDDEN_DEPS = {
    "axum",
    "clap",
    "tauri",
    "tower",
    "tower-http",
    "prism-server",
}

SERVER_LAYER_FORBIDDEN: dict[str, tuple[str, ...]] = {
    "domain": ("crate::app", "crate::infra", "crate::adapter", "axum", "reqwest"),
    "app": ("crate::infra", "crate::adapter", "axum"),
    "infra": ("crate::adapter", "axum"),
}

WEB_SRC = ROOT / "apps" / "web" / "src"
FSD_RANK: dict[str, int] = {
    "app": 5,
    "routes": 4,
    "widgets": 3,
    "features": 2,
    "entities": 1,
    "shared": 0,
}
SLICED_LAYERS = {"widgets", "features", "entities"}
TS_IMPORT_RE = re.compile(
    r"""(?:import|export)\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']|import\s*\(\s*["']([^"']+)["']\s*\)"""
)
UNSAFE_USAGE_RE = re.compile(r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b|extern\b)")


def check_crate_boundaries() -> list[str]:
    violations: list[str] = []
    if not CRATES_DIR.is_dir():
        return [f"Missing crates directory: {CRATES_DIR}"]

    expected_dirs = {"protocol", "hal", "engine", "server"}
    actual_dirs = {p.name for p in CRATES_DIR.iterdir() if p.is_dir()}
    if not expected_dirs.issubset(actual_dirs):
        missing = sorted(expected_dirs - actual_dirs)
        violations.append(f"crates/: missing expected 4-crate directories: {', '.join(missing)}")
    for legacy in ("prism-infer", "prism-infer-hal", "prism-infer-protocol"):
        if (CRATES_DIR / legacy).exists():
            violations.append(f"crates/{legacy}: legacy crate directory must be removed")

    for manifest in sorted(CRATES_DIR.glob("*/Cargo.toml")):
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        pkg_name = str(data.get("package", {}).get("name") or manifest.parent.name)
        deps = set(data.get("dependencies", {}).keys()) | set(
            data.get("dev-dependencies", {}).keys()
        )
        rel = manifest.relative_to(ROOT)

        for dep in sorted(d for d in deps if d.startswith("orion-")):
            violations.append(
                f"{rel}: `{pkg_name}` must remain completely independent of Orion crate `{dep}`"
            )

        if pkg_name == "prism-protocol":
            for dep in sorted(deps & PROTOCOL_FORBIDDEN_DEPS):
                violations.append(
                    f"{rel}: `prism-protocol` must stay zero-IO (forbidden dep `{dep}`)"
                )

        if pkg_name == "prism-engine":
            for dep in sorted(deps & ENGINE_FORBIDDEN_DEPS):
                violations.append(
                    f"{rel}: `prism-engine` cannot depend on transport/CLI/server crate `{dep}`"
                )

        if pkg_name in {"prism-protocol", "prism-engine", "prism-server"}:
            rust_lints = data.get("lints", {}).get("rust", {})
            if rust_lints.get("unsafe_code") == "allow":
                violations.append(
                    f"{rel}: `{pkg_name}` must forbid unsafe_code (only `prism-hal` is the FFI fence)"
                )

    desktop_manifest = ROOT / "apps" / "desktop" / "Cargo.toml"
    if not desktop_manifest.is_file():
        violations.append("Missing desktop manifest: apps/desktop/Cargo.toml")
    else:
        data = tomllib.loads(desktop_manifest.read_text(encoding="utf-8"))
        pkg_name = str(data.get("package", {}).get("name") or "prism-desktop")
        deps = (
            set(data.get("dependencies", {}).keys())
            | set(data.get("dev-dependencies", {}).keys())
            | set(data.get("build-dependencies", {}).keys())
        )
        rel = desktop_manifest.relative_to(ROOT)

        for dep in sorted(d for d in deps if d.startswith("orion-")):
            violations.append(
                f"{rel}: `{pkg_name}` must remain completely independent of Orion crate `{dep}`"
            )

        if "prism-hal" in deps:
            violations.append(
                f"{rel}: `{pkg_name}` cannot directly depend on `prism-hal` (use `prism-engine` / `prism-server`)"
            )

        rust_lints = data.get("lints", {}).get("rust", {})
        if rust_lints.get("unsafe_code") == "allow":
            violations.append(
                f"{rel}: `{pkg_name}` must forbid unsafe_code (only `crates/hal` is the FFI fence)"
            )

    return violations


def _split_top_level_cfg_args(raw: str) -> list[str]:
    args: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(raw):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            part = raw[start:idx].strip()
            if part:
                args.append(part)
            start = idx + 1
    tail = raw[start:].strip()
    if tail:
        args.append(tail)
    return args


def _is_test_only_cfg(expr: str) -> bool:
    cleaned = expr.strip()
    if cleaned == "test":
        return True
    for op, combinator in (("all(", any), ("any(", all)):
        if cleaned.startswith(op) and cleaned.endswith(")"):
            depth = 0
            matched_end = -1
            for idx in range(len(op) - 1, len(cleaned)):
                ch = cleaned[idx]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        matched_end = idx
                        break
            if matched_end == len(cleaned) - 1:
                inner = cleaned[len(op) : -1]
                args = _split_top_level_cfg_args(inner)
                return bool(args) and combinator(_is_test_only_cfg(arg) for arg in args)
    return False


def _match_raw_string_start(text: str, i: int) -> tuple[int, int] | None:
    """If `text[i:]` starts a Rust raw string (`r#*"..."#*`, `br#*"..."#*`, `cr#*"..."#*`),
    returns `(open_quote_idx, hash_count)`.
    """
    n = len(text)
    if i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_"):
        return None
    pos = i
    if pos < n and text[pos] in ("b", "c"):
        pos += 1
    if pos >= n or text[pos] != "r":
        return None
    pos += 1
    hashes = 0
    while pos < n and text[pos] == "#":
        hashes += 1
        pos += 1
    if pos < n and text[pos] == '"':
        return pos, hashes
    return None


def _strip_rust_comments_and_literals(text: str) -> str:
    """Replaces Rust comments and string/char literal interiors with spaces while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i : i + 2] == "//":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if text[i : i + 2] == "/*":
            out.append("  ")
            i += 2
            depth = 1
            while i < n and depth > 0:
                if text[i : i + 2] == "/*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif text[i : i + 2] == "*/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
            continue

        raw_match = _match_raw_string_start(text, i)
        if raw_match is not None:
            quote_idx, hashes = raw_match
            closing = '"' + ("#" * hashes)
            out.append(" " * (quote_idx - i))
            out.append('"')
            i = quote_idx + 1
            while i < n:
                if text.startswith(closing, i):
                    out.append('"')
                    out.append(" " * hashes)
                    i += len(closing)
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue

        is_prefixed_str = (
            i + 1 < n
            and text[i] in ("b", "c")
            and text[i + 1] == '"'
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        )
        if text[i] == '"' or is_prefixed_str:
            if is_prefixed_str:
                out.append(" ")
                i += 1
            out.append('"')
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\":
                    if i + 1 < n and text[i + 1] == "\n":
                        out.append(" \n")
                    else:
                        out.append("  " if i + 1 < n else " ")
                    i += 2 if i + 1 < n else 1
                    continue
                if ch == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue

        is_byte_char = (
            i + 1 < n
            and text[i] == "b"
            and text[i + 1] == "'"
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        )
        if text[i] == "'" or is_byte_char:
            quote_idx = i + 1 if is_byte_char else i
            inner_start = quote_idx + 1
            if inner_start < n and text[inner_start] == "\\":
                end_quote = -1
                j = inner_start + 2 if inner_start + 1 < n else n
                while j < min(n, inner_start + 14):
                    if text[j] == "\n":
                        break
                    if text[j] == "'":
                        end_quote = j
                        break
                    j += 1
                if end_quote != -1:
                    if is_byte_char:
                        out.append(" ")
                    out.append("'" + (" " * (end_quote - inner_start)) + "'")
                    i = end_quote + 1
                    continue
            elif (
                inner_start + 1 < n
                and text[inner_start] not in ("\n", "'", "\\")
                and text[inner_start + 1] == "'"
            ):
                if is_byte_char:
                    out.append(" ")
                out.append("' '")
                i = inner_start + 2
                continue

        out.append(text[i])
        i += 1
    return "".join(out)


def _iter_non_test_code_lines(rs_file: Path):
    sanitized = _strip_rust_comments_and_literals(rs_file.read_text(encoding="utf-8"))
    out: list[str] = []
    pending_cfg_test = False
    in_cfg_test = False
    cfg_depth = 0
    i = 0
    n = len(sanitized)

    def append_blanks(slice_text: str) -> None:
        for ch in slice_text:
            out.append("\n" if ch == "\n" else " ")

    while i < n:
        if in_cfg_test:
            ch = sanitized[i]
            if ch == "{":
                cfg_depth += 1
            elif ch == "}":
                cfg_depth -= 1
                if cfg_depth <= 0:
                    in_cfg_test = False
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if sanitized[i : i + 2] == "#[":
            bracket_depth = 1
            j = i + 2
            while j < n and bracket_depth > 0:
                if sanitized[j] == "[":
                    bracket_depth += 1
                elif sanitized[j] == "]":
                    bracket_depth -= 1
                j += 1
            if bracket_depth == 0:
                attr_inner = sanitized[i + 2 : j - 1].strip()
                cfg_match = re.match(r"^cfg\s*\((.*)\)$", attr_inner, re.DOTALL)
                if cfg_match and _is_test_only_cfg(cfg_match.group(1)):
                    pending_cfg_test = True
                    append_blanks(sanitized[i:j])
                    i = j
                    continue
                if pending_cfg_test:
                    append_blanks(sanitized[i:j])
                    i = j
                    continue
                out.append(sanitized[i:j])
                i = j
                continue

        if pending_cfg_test:
            ch = sanitized[i]
            out.append("\n" if ch == "\n" else " ")
            if ch == "{":
                in_cfg_test = True
                pending_cfg_test = False
                cfg_depth = 1
            elif ch == ";":
                pending_cfg_test = False
            i += 1
            continue

        out.append(sanitized[i])
        i += 1

    for lineno, code in enumerate("".join(out).splitlines(), 1):
        yield lineno, code


def check_unsafe_boundaries() -> list[str]:
    violations: list[str] = []
    safe_crates = {
        CRATES_DIR / "protocol" / "src": ("lib.rs",),
        CRATES_DIR / "engine" / "src": ("lib.rs",),
        CRATES_DIR / "server" / "src": ("lib.rs", "main.rs"),
        ROOT / "apps" / "desktop" / "src": ("lib.rs", "main.rs"),
    }
    for src_dir, entry_files in safe_crates.items():
        if not src_dir.is_dir():
            violations.append(f"Missing safe crate src directory: {src_dir.relative_to(ROOT)}")
            continue
        for entry in entry_files:
            ep = src_dir / entry
            if not ep.is_file():
                violations.append(f"Missing crate root file: {ep.relative_to(ROOT)}")
            elif "#![forbid(unsafe_code)]" not in ep.read_text(encoding="utf-8"):
                violations.append(
                    f"{ep.relative_to(ROOT)}: missing `#![forbid(unsafe_code)]`"
                )
        for rs_file in sorted(src_dir.rglob("*.rs")):
            for lineno, code in _iter_non_test_code_lines(rs_file):
                if "#![forbid(unsafe_code)]" in code:
                    continue
                if UNSAFE_USAGE_RE.search(code):
                    violations.append(
                        f"{rs_file.relative_to(ROOT)}:{lineno}: unsafe code is forbidden outside `crates/hal`"
                    )
    return violations


def check_server_layers() -> list[str]:
    violations: list[str] = []
    server_src = CRATES_DIR / "server" / "src"
    if not server_src.is_dir():
        return [f"Missing server src directory: {server_src.relative_to(ROOT)}"]

    for rs_file in sorted(server_src.rglob("*.rs")):
        rel = rs_file.relative_to(server_src)
        if len(rel.parts) < 2:
            continue
        layer = rel.parts[0]
        forbidden = SERVER_LAYER_FORBIDDEN.get(layer)
        if not forbidden:
            continue
        for lineno, code in _iter_non_test_code_lines(rs_file):
            for token in forbidden:
                if re.search(rf"\b{re.escape(token)}\b", code):
                    violations.append(
                        f"{rs_file.relative_to(ROOT)}:{lineno}: server layer `{layer}` cannot reference `{token}`"
                    )
    return violations


def resolve_web_import(file_path: Path, spec: str) -> tuple[str, str | None, str | None] | None:
    """Returns (layer, slice_name, subpath_within_slice) for internal imports, else None."""
    if spec.startswith("@/"):
        parts = Path(spec[2:]).parts
    elif spec.startswith("."):
        resolved = (file_path.parent / spec).resolve()
        try:
            parts = resolved.relative_to(WEB_SRC.resolve()).parts
        except ValueError:
            return None
    else:
        return None

    if not parts or parts[0] not in FSD_RANK:
        return None

    layer = parts[0]
    slice_name = parts[1] if layer in SLICED_LAYERS and len(parts) >= 2 else None
    subpath = "/".join(parts[2:]) if layer in SLICED_LAYERS and len(parts) >= 3 else None
    return layer, slice_name, subpath


def check_web_fsd() -> list[str]:
    violations: list[str] = []
    if not WEB_SRC.is_dir():
        return [f"Missing Web source directory: {WEB_SRC}"]

    for ts_file in sorted(WEB_SRC.rglob("*.ts*")):
        rel = ts_file.relative_to(WEB_SRC)
        if not rel.parts:
            continue
        src_layer = rel.parts[0]
        if src_layer not in FSD_RANK:
            continue
        src_slice = rel.parts[1] if src_layer in SLICED_LAYERS and len(rel.parts) >= 2 else None

        content = ts_file.read_text(encoding="utf-8")
        for match in TS_IMPORT_RE.finditer(content):
            spec = match.group(1) or match.group(2)
            if not spec:
                continue
            target = resolve_web_import(ts_file, spec)
            if target is None:
                continue

            tgt_layer, tgt_slice, tgt_subpath = target
            lineno = content.count("\n", 0, match.start()) + 1
            rel_label = ts_file.relative_to(ROOT)

            if FSD_RANK[tgt_layer] > FSD_RANK[src_layer]:
                violations.append(
                    f"{rel_label}:{lineno}: FSD upward import `{src_layer}` -> `{tgt_layer}` (`{spec}`)"
                )
                continue

            if src_layer == "features" and tgt_layer == "features" and src_slice != tgt_slice:
                violations.append(
                    f"{rel_label}:{lineno}: FSD cross-slice import inside `features` (`{src_slice}` -> `{tgt_slice}`)"
                )
                continue

            if (
                tgt_layer in SLICED_LAYERS
                and tgt_subpath
                and tgt_subpath not in {"index", "index.ts", "index.tsx"}
            ):
                same_slice = src_layer == tgt_layer and src_slice == tgt_slice
                if not same_slice:
                    violations.append(
                        f"{rel_label}:{lineno}: FSD deep import bypasses slice public API `{tgt_layer}/{tgt_slice}/index.ts` (`{spec}`)"
                    )

    return violations


def main() -> int:
    violations = [
        *check_crate_boundaries(),
        *check_unsafe_boundaries(),
        *check_server_layers(),
        *check_web_fsd(),
    ]
    if violations:
        print("prism-infer architecture boundary check FAILED:")
        for item in violations:
            print(f"  - {item}")
        return 1

    print(
        "prism-infer architecture boundary check OK "
        "(4-crate boundaries + desktop shell + server 4-layer hexagonal + Web FSD 5-layer)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
