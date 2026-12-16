"""Package CLI archives and collect GUI installers using only the Python standard library."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
PLATFORMS = ("macos-arm64", "windows-x64", "linux-arm64", "linux-x64")
PLATFORM_PLUGINS: dict[str, tuple[str, ...]] = {
    "windows-x64": (
        "prism_hal_cuda13.dll",
        "prism_hal_cuda12.dll",
        "prism_hal_cuda.dll",
        "prism_hal_vulkan.dll",
    ),
    "linux-x64": (
        "libprism_hal_cuda13.so",
        "libprism_hal_cuda12.so",
        "libprism_hal_cuda.so",
        "libprism_hal_vulkan.so",
    ),
    "linux-arm64": (
        "libprism_hal_cuda13.so",
        "libprism_hal_cuda12.so",
        "libprism_hal_cuda.so",
        "libprism_hal_vulkan.so",
    ),
    "macos-arm64": (),
}
GUI_BUNDLE_TARGETS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "macos-arm64": (("dmg", "*.dmg", ".dmg"),),
    "windows-x64": (("nsis", "*-setup.exe", "-setup.exe"), ("msi", "*.msi", ".msi")),
    "linux-x64": (("deb", "*.deb", ".deb"), ("appimage", "*.AppImage", ".AppImage")),
    "linux-arm64": (("deb", "*.deb", ".deb"), ("appimage", "*.AppImage", ".AppImage")),
}


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _builtin_backends(platform: str) -> str:
    if platform.startswith("macos"):
        return "Metal 4/3, CPU Accelerate"
    return "CPU"


def _validate_release_meta(label: str) -> None:
    """Verify VERSION matches Cargo.toml and preview label is ASCII alphanumeric."""
    cargo_version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
    if cargo_version != VERSION:
        raise ValueError("VERSION and Cargo workspace version disagree")
    if label and (not label.startswith("-") or not label[1:].isascii() or not label[1:].isalnum()):
        raise ValueError("use an alphanumeric preview label")


def _write_sha256(artifact: Path, out: Path) -> Path:
    """Write an LF-terminated .sha256 file beside the artifact."""
    with artifact.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    checksum = out / f"{artifact.name}.sha256"
    checksum.write_bytes(f"{digest}  {artifact.name}\n".encode("ascii"))
    return checksum


def pack_cli(platform: str, binary: Path, plugins: Path, notices: Path, out: Path, label: str) -> Path:
    """Create a standalone CLI release archive containing prism, configs, docs, and HAL plugins."""
    _validate_release_meta(label)
    if not binary.is_file():
        raise FileNotFoundError(f"CLI binary not found: {binary}")
    if not notices.is_file():
        raise FileNotFoundError(f"Notices file not found: {notices}")
    name = f"prism-infer-cli-{VERSION}{label}-{platform}"
    windows = platform.startswith("windows")
    mac = platform.startswith("macos")
    exe = "prism.exe" if windows else "prism"
    source = ROOT / "deploy" / "portable"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / name
        folder.mkdir()
        shutil.copy2(binary, folder / exe)
        (folder / exe).chmod(0o755)
        for doc in ["LICENSE", "THIRD_PARTY_NOTICES", "VERSION", "config/engine.example.toml"]:
            shutil.copyfile(ROOT / doc, folder / Path(doc).name)
        shutil.copyfile(ROOT / "config/engine.localhost.toml", folder / "engine.toml")
        shutil.copyfile(source / "README.txt", folder / "README.txt")
        shutil.copyfile(notices, folder / "DEPENDENCIES.txt")
        included = []
        for filename in PLATFORM_PLUGINS[platform]:
            if (plugins / filename).is_file():
                shutil.copyfile(plugins / filename, folder / filename)
                (folder / filename).chmod(0o644)
                included.append(filename)
        build_lines = [
            f"Package: {name}",
            f"Platform: {platform}",
            f"Git SHA: {_git_sha()}",
            f"Built-in backends: {_builtin_backends(platform)}",
            f"Bundled plugins: {', '.join(included) or 'none'}",
            "Driver / OS requirements:",
            "  - CUDA 13 plugin: NVIDIA driver >= R580 / CUDA 13.0",
            "  - CUDA 12 plugin: NVIDIA driver >= 525.60 Linux / 527.41 Windows / CUDA 12.0",
            "  - macOS: >= 13.0 Apple Silicon, ad-hoc unsigned (run: xattr -dr com.apple.quarantine .)",
            "  - Linux: glibc <= 2.35",
            "Usage: Run './prism doctor' (or 'prism.exe doctor'), './prism serve --config engine.toml', or './prism run <model> \"...\"'",
            f"Source: prism-infer-{VERSION}{label}-source.tar.gz (MIT, alongside binaries)",
            "",
        ]
        (folder / "BUILD.txt").write_text("\n".join(build_lines), encoding="utf-8")
        if mac or windows:
            archive = out / f"{name}.zip"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                for entry in sorted(folder.iterdir()):
                    bundle.write(entry, f"{name}/{entry.name}")
        else:
            archive = out / f"{name}.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(folder, arcname=name)
    _write_sha256(archive, out)
    print(archive)
    return archive


def pack_gui(platform: str, bundle_dir: Path, out: Path, label: str) -> list[Path]:
    """Collect and normalize Tauri GUI installers into the release output directory."""
    _validate_release_meta(label)
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"GUI bundle directory not found: {bundle_dir}")
    out.mkdir(parents=True, exist_ok=True)
    base_name = f"prism-infer-gui-{VERSION}{label}-{platform}"
    collected: list[Path] = []
    for subdir, pattern, suffix in GUI_BUNDLE_TARGETS[platform]:
        target_dir = bundle_dir / subdir
        if not target_dir.is_dir():
            continue
        matches = sorted(path for path in target_dir.glob(pattern) if path.is_file())
        if not matches:
            continue
        if len(matches) > 1:
            raise RuntimeError(f"Expected 1 GUI installer in {target_dir} matching {pattern}, found {len(matches)}: {matches}")
        dest = out / f"{base_name}{suffix}"
        shutil.copy2(matches[0], dest)
        _write_sha256(dest, out)
        print(dest)
        collected.append(dest)
    if not collected:
        raise FileNotFoundError(f"No expected GUI installer files found in {bundle_dir} for {platform}")
    return collected


def pack(platform: str, binary: Path, plugins: Path, notices: Path, out: Path, label: str) -> Path:
    """Backward-compatible wrapper for CLI archive packaging."""
    return pack_cli(platform, binary, plugins, notices, out, label)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("platform", choices=PLATFORMS)
    cli.add_argument("--mode", choices=("cli", "gui"), default=None)
    cli.add_argument("--binary", type=Path)
    cli.add_argument("--bundle-dir", "--gui-bundle-dir", dest="bundle_dir", type=Path)
    cli.add_argument("--plugins", type=Path, default=ROOT / "target/hal")
    cli.add_argument("--notices", type=Path, default=ROOT / "target/DEPENDENCIES.txt")
    cli.add_argument("--out", type=Path, default=ROOT / "target/packages")
    cli.add_argument("--label", default="")
    args = cli.parse_args()
    mode = args.mode or ("gui" if args.bundle_dir and not args.binary else "cli")
    if mode == "gui":
        if args.bundle_dir is None:
            cli.error("--bundle-dir (or --gui-bundle-dir) is required for --mode gui")
        pack_gui(args.platform, args.bundle_dir, args.out, args.label)
    else:
        if args.binary is None:
            cli.error("--binary is required for --mode cli")
        pack_cli(args.platform, args.binary, args.plugins, args.notices, args.out, args.label)
