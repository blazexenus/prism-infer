#ifndef PRISM_COPROC_ABI_H
#define PRISM_COPROC_ABI_H

/*
 * Unified ABI 210 NPU Coprocessor Contract Forwarding Header.
 *
 * Canonical dynamic plugin naming conventions across platforms:
 *   1. apple_ane    : libprism_coproc_apple_ane.dylib   (macOS Apple Neural Engine / CoreML / BNNS)
 *   2. intel_npu    : prism_coproc_intel_npu.dll / libprism_coproc_intel_npu.so   (Level Zero / OpenVINO)
 *   3. amd_xdna     : prism_coproc_amd_xdna.dll  / libprism_coproc_amd_xdna.so    (AMD XRT / XDNA2)
 *   4. qualcomm_qnn : prism_coproc_qualcomm_qnn.dll / libprism_coproc_qualcomm_qnn.so (Hexagon HTP / QNN)
 *   5. arm_edge_npu : libprism_coproc_arm_edge_npu.so (ARM Ethos / RKNN / NPU HAL)
 *   6. riscv_npu    : libprism_coproc_riscv_npu.so    (RISC-V NPU HAL)
 *   7. windows_ml   : prism_coproc_windows_ml.dll     (Windows 11 24H2+ Windows ML)
 *
 * Every plugin exports: `const PrismCoprocVTable* prism_coproc_plugin_vtable(void);`
 */

#include "../prism_coproc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_COPROC_PLUGIN_SYMBOL "prism_coproc_plugin_vtable"
#define PRISM_COPROC_BACKEND_COUNT 7u

#define PRISM_COPROC_SLUG_APPLE_ANE "apple_ane"
#define PRISM_COPROC_SLUG_INTEL_NPU "intel_npu"
#define PRISM_COPROC_SLUG_AMD_XDNA "amd_xdna"
#define PRISM_COPROC_SLUG_QUALCOMM_QNN "qualcomm_qnn"
#define PRISM_COPROC_SLUG_ARM_EDGE_NPU "arm_edge_npu"
#define PRISM_COPROC_SLUG_RISCV_NPU "riscv_npu"
#define PRISM_COPROC_SLUG_WINDOWS_ML "windows_ml"

static inline const char* prism_coproc_backend_slug(PrismCoprocBackendKind kind) {
    switch (kind) {
        case PRISM_COPROC_BACKEND_APPLE_ANE: return PRISM_COPROC_SLUG_APPLE_ANE;
        case PRISM_COPROC_BACKEND_INTEL_NPU: return PRISM_COPROC_SLUG_INTEL_NPU;
        case PRISM_COPROC_BACKEND_AMD_XDNA: return PRISM_COPROC_SLUG_AMD_XDNA;
        case PRISM_COPROC_BACKEND_QUALCOMM_QNN: return PRISM_COPROC_SLUG_QUALCOMM_QNN;
        case PRISM_COPROC_BACKEND_ARM_EDGE_NPU: return PRISM_COPROC_SLUG_ARM_EDGE_NPU;
        case PRISM_COPROC_BACKEND_RISCV_NPU: return PRISM_COPROC_SLUG_RISCV_NPU;
        case PRISM_COPROC_BACKEND_WINDOWS_ML: return PRISM_COPROC_SLUG_WINDOWS_ML;
        default: return "unknown";
    }
}

#ifdef __cplusplus
}
#endif

#endif /* PRISM_COPROC_ABI_H */
