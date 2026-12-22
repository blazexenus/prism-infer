#!/usr/bin/env bash
set -euo pipefail

# Unified Linux / WSL2 Out-of-Tree HAL Plugin Builder (`prism-infer` ABI 210)
# Usage:
#   ./scripts/build-linux-hal.sh [all|cuda|cuda13|cuda12|vulkan]
#
# Environment:
#   CUDA_HOME  Optional CUDA Toolkit root (e.g. /usr/local/cuda-13.5)
#   NVCC       Optional explicit path to nvcc binary
#   CC         Optional C compiler for Vulkan plugin (default: cc)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${REPO_ROOT}/crates/hal/csrc"
OUT_DIR="${REPO_ROOT}/target/hal"

TARGET="${1:-all}"
mkdir -p "${OUT_DIR}"

detect_nvcc() {
    if [[ -n "${NVCC:-}" && -x "${NVCC}" ]]; then
        echo "${NVCC}"
        return 0
    fi
    if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
        echo "${CUDA_HOME}/bin/nvcc"
        return 0
    fi
    if command -v nvcc >/dev/null 2>&1; then
        command -v nvcc
        return 0
    fi
    for cand in /usr/local/cuda/bin/nvcc /usr/local/cuda-13*/bin/nvcc /usr/local/cuda-12*/bin/nvcc; do
        if [[ -x "${cand}" ]]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

build_vulkan() {
    local cc_bin="${CC:-cc}"
    local out_so="${OUT_DIR}/libprism_hal_vulkan.so"
    echo "[build-linux-hal] Building Vulkan HAL plugin -> ${out_so} (cc=${cc_bin})"
    "${cc_bin}" -std=c11 -O3 -shared -fPIC -Wall -Wextra \
        -DPRISM_VULKAN_BUILD_PLUGIN=1 \
        -I"${SRC_DIR}" \
        "${SRC_DIR}/vulkan/prism_hal_vulkan.c" \
        "${SRC_DIR}/prism_exec_runtime.c" \
        -ldl -lm -lpthread \
        -o "${out_so}"
    echo "[build-linux-hal] Built ${out_so}"
}

build_cuda() {
    local slot="$1"
    local nvcc_bin
    if ! nvcc_bin="$(detect_nvcc)"; then
        echo "[build-linux-hal] ERROR: nvcc not found (set CUDA_HOME or NVCC)" >&2
        exit 1
    fi

    local ver_line major minor
    ver_line="$("${nvcc_bin}" --version | grep -i 'release' | head -n 1 || true)"
    major="$(echo "${ver_line}" | sed -nE 's/.*release[[:space:]]+([0-9]+)\.([0-9]+).*/\1/p')"
    minor="$(echo "${ver_line}" | sed -nE 's/.*release[[:space:]]+([0-9]+)\.([0-9]+).*/\2/p')"
    major="${major:-0}"
    minor="${minor:-0}"

    local out_name=""
    case "${slot}" in
        cuda13)
            out_name="libprism_hal_cuda13.so"
            ;;
        cuda12)
            out_name="libprism_hal_cuda12.so"
            ;;
        cuda)
            if [[ "${major}" -ge 13 ]]; then
                out_name="libprism_hal_cuda13.so"
            elif [[ "${major}" -eq 12 ]]; then
                out_name="libprism_hal_cuda12.so"
            else
                out_name="libprism_hal_cuda.so"
            fi
            ;;
        *)
            echo "[build-linux-hal] ERROR: unknown CUDA slot '${slot}'" >&2
            exit 2
            ;;
    esac

    local -a gencodes=()
    if [[ -n "${PRISM_CUDA_ARCHS:-}" ]]; then
        for arch in ${PRISM_CUDA_ARCHS}; do
            gencodes+=(-gencode "arch=compute_${arch},code=sm_${arch}")
        done
    else
        gencodes=(
            -gencode arch=compute_75,code=sm_75
            -gencode arch=compute_80,code=sm_80
            -gencode arch=compute_86,code=sm_86
            -gencode arch=compute_89,code=sm_89
            -gencode arch=compute_90,code=sm_90
        )
        if [[ "${major}" -ge 13 || ( "${major}" -eq 12 && "${minor}" -ge 8 ) ]]; then
            gencodes+=(
                -gencode arch=compute_120,code=sm_120
                -gencode arch=compute_120,code=compute_120
                -gencode arch=compute_120a,code=sm_120a
            )
        else
            gencodes+=(
                -gencode arch=compute_90,code=compute_90
            )
        fi
    fi

    local compat_hdr="${SRC_DIR}/cuda/cuda_glibc_compat.h"
    local xcomp_flags="-fPIC -Wall -Wextra"
    if [[ -f "${compat_hdr}" ]]; then
        xcomp_flags="${xcomp_flags} -include ${compat_hdr}"
    fi

    local out_so="${OUT_DIR}/${out_name}"
    echo "[build-linux-hal] Building CUDA HAL plugin (nvcc=${nvcc_bin}, CUDA ${major}.${minor}) -> ${out_so}"
    "${nvcc_bin}" -std=c++17 -O3 -shared --cudart static \
        -Xcompiler "${xcomp_flags}" \
        -I"${SRC_DIR}" -I"${SRC_DIR}/cuda" \
        "${gencodes[@]}" \
        "${SRC_DIR}/prism_hal_cuda_plugin.cu" \
        -ldl -lpthread \
        -o "${out_so}"
    echo "[build-linux-hal] Built ${out_so}"
}

case "${TARGET}" in
    vulkan)
        build_vulkan
        ;;
    cuda|cuda13|cuda12)
        build_cuda "${TARGET}"
        ;;
    all)
        build_vulkan
        if detect_nvcc >/dev/null 2>&1; then
            build_cuda "cuda"
        else
            echo "[build-linux-hal] nvcc not detected; built Vulkan plugin only (set CUDA_HOME to also build CUDA)."
        fi
        ;;
    -h|--help)
        echo "Usage: $(basename "$0") [all|cuda|cuda13|cuda12|vulkan]"
        exit 0
        ;;
    *)
        echo "Usage: $(basename "$0") [all|cuda|cuda13|cuda12|vulkan]" >&2
        exit 2
        ;;
esac
