"""Inventory installed JS and Cargo dependencies for a native portable build."""
import collections
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def packages():
    host = next(line.split()[1] for line in subprocess.check_output(
        ["rustc", "-vV"], cwd=ROOT, text=True
    ).splitlines() if line.startswith("host:"))
    metadata = json.loads(subprocess.check_output([
        "cargo", "metadata", "--format-version", "1", "--locked",
        "--features", "prism-server/embed-web-ui", "--filter-platform", host
    ], cwd=ROOT))
    for package in metadata["packages"]:
        if package["source"] is not None:
            yield ("Cargo", package["name"], package["version"]), (
                package["license"], Path(package["manifest_path"]).parent
            )
    store = ROOT / "node_modules/.pnpm"
    if not store.is_dir():
        raise FileNotFoundError("Run pnpm install --frozen-lockfile before packaging")
    for pattern in ("*/node_modules/*/package.json", "*/node_modules/@*/*/package.json"):
        for manifest in store.glob(pattern):
            if manifest.parent.is_symlink():
                continue
            package = json.loads(manifest.read_bytes())
            if package.get("name") and package.get("version"):
                yield ("npm", package["name"], package["version"]), (
                    package.get("license"), manifest.parent
                )


def main():
    inventory = dict(packages())
    if not any(kind == "npm" for kind, _, _ in inventory):
        raise ValueError("No JS dependencies found in pnpm install")
    lines = [
        "Dependency notices for this local build. Includes build and test dependencies.",
        "Inventory from Cargo metadata and the pnpm install. Bundled license and notice files follow when present.",
        "Note: When optional prebuilt CUDA HAL plugins (libprism_hal_cuda.so / prism_hal_cuda.dll) are bundled, they link NVIDIA CUDA Runtime (cudart_static) governed by the NVIDIA CUDA Toolkit EULA, Attachment A (Redistributable Components).",
        "",
    ]
    cuda_plugins = [
        path
        for path in (
            ROOT / "target/hal/prism_hal_cuda.dll",
            ROOT / "target/hal/libprism_hal_cuda.so",
        )
        if path.is_file()
    ]
    if cuda_plugins:
        bundled = ", ".join(p.name for p in cuda_plugins)
        lines.extend([
            f"CUDA-HAL {bundled}   NVIDIA CUDA Toolkit EULA (cudart_static)",
            "",
        ])
    texts = collections.defaultdict(list)
    missing = 0
    for key, (license_id, folder) in sorted(inventory.items()):
        name = " ".join(key)
        lines.append(f"{name}   {license_id or 'see package metadata'}")
        found = False
        for path in sorted(folder.iterdir()):
            if not path.name.lower().startswith(("license", "licence", "copying", "notice", "copyright")):
                continue
            for doc in [path] if path.is_file() else sorted(path.rglob("*")):
                if doc.is_file():
                    text = doc.read_text(encoding="utf-8", errors="replace").strip()
                    if text:
                        texts[text].append(f"{name} / {doc.name}")
                        found = True
        if not found:
            missing += 1
    for text, names in texts.items():
        lines.extend(["", "-" * 74, *names, "", text])
    dest = ROOT / "target/DEPENDENCIES.txt"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{dest} covers {len(inventory)} packages, {missing} without a separate notice file at root")


if __name__ == "__main__":
    main()
