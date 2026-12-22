/* ==================== Production CUDA Device-Only GEMV Decode Floor Microbench ==================== */
#ifndef PRISM_HAL_CUDA_DECODE_FLOOR_CUH
#define PRISM_HAL_CUDA_DECODE_FLOOR_CUH

#include <cmath>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t quant_mode;
    uint32_t ggml_type;
    uint32_t rows;
    uint32_t cols;
    uint32_t group_size;
    uint32_t slot_weight_bytes;
    uint32_t slot_scale_bytes;
    uint32_t num_slots;
    uint32_t warmup_iters;
    uint32_t measure_iters;
    const uint8_t* sample_weight_slot;
    const uint8_t* sample_scale_slot;
    const float* x_vec;
} PrismCudaGemvBenchSpec;

typedef struct {
    double measured_gbps;
    double avg_us;
    uint64_t bytes_per_iter;
} PrismCudaGemvBenchResult;

static inline int cg_bench_resolve_ggml_kind(uint32_t ggml_type_id, uint32_t* out_kind) {
    if (cg_ggml_kind_from_type_id(ggml_type_id, out_kind)) {
        return 1;
    }
    if (ggml_type_id == 10u) {
        if (out_kind) *out_kind = CG_GGML_Q2_K;
        return 1;
    }
    return 0;
}

static inline void cg_bench_launch_one_iter(
    cudaStream_t stream,
    uint32_t quant_mode,
    uint32_t ggml_kind,
    uint32_t rows,
    uint32_t cols,
    uint32_t group_size,
    const float* d_x,
    int8_t* d_xq,
    float* d_xs,
    float2* d_xds,
    const uint8_t* w_ptr,
    const uint8_t* s_ptr,
    const float* d_dummy_bias,
    float* d_y
) {
    if (quant_mode == PRISM_METAL_QUANT_GGML) {
        (void)cg_dispatch_ggml_gemv_ext(
            stream, ggml_kind, d_x, d_xq, d_xds, cols,
            w_ptr, NULL, d_y, rows, cols, 0u, d_dummy_bias);
        return;
    }

    uint32_t safe_gs = (group_size > 0u) ? group_size : cols;
    uint32_t gpr = (cols + safe_gs - 1u) / safe_gs;

    if (quant_mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || quant_mode == PRISM_METAL_QUANT_W8) {
        uint32_t is_w4 = (quant_mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
        int can_dp4a = (safe_gs == 64u && d_xq && d_xs && rows >= 512u &&
                        ((is_w4 && (cols & 255u) == 0u) || (!is_w4 && (cols & 127u) == 0u)));
        if (can_dp4a) {
            ck_quantize_q8_64<<<dim3(cols >> 6, 1u), 32, 0, stream>>>(d_x, d_xq, d_xs, cols);
            if (rows >= 2048u) {
                uint32_t blocks = (rows + 15u) / 16u;
                if (is_w4) {
                    ck_gemv_w4_dp4a_2r<<<blocks, 256, 0, stream>>>(
                        d_xq, d_xs, w_ptr, (const __half*)s_ptr, d_dummy_bias, d_y, rows, cols, gpr, 0u, 0u);
                } else {
                    ck_gemv_w8_dp4a_2r<<<blocks, 256, 0, stream>>>(
                        d_xq, d_xs, (const int8_t*)w_ptr, (const __half*)s_ptr, d_dummy_bias, d_y, rows, cols, gpr, 0u, 0u);
                }
            } else {
                uint32_t blocks = (rows + 7u) / 8u;
                if (is_w4) {
                    ck_gemv_w4_dp4a<<<blocks, 256, 0, stream>>>(
                        d_xq, d_xs, w_ptr, (const __half*)s_ptr, d_dummy_bias, d_y, rows, cols, gpr, 0u, 0u);
                } else {
                    ck_gemv_w8_dp4a<<<blocks, 256, 0, stream>>>(
                        d_xq, d_xs, (const int8_t*)w_ptr, (const __half*)s_ptr, d_dummy_bias, d_y, rows, cols, gpr, 0u, 0u);
                }
            }
            return;
        }
        uint32_t blocks = (rows + 15u) / 16u;
        if (is_w4) {
            ck_gemv_w4_4w<<<blocks, 128, 0, stream>>>(
                d_x, w_ptr, (const __half*)s_ptr, d_dummy_bias, d_y, rows, cols, safe_gs, gpr, 0u, 0u);
        } else {
            ck_gemv_w8_4w<<<blocks, 128, 0, stream>>>(
                d_x, (const int8_t*)w_ptr, (const __half*)s_ptr, d_dummy_bias, d_y, rows, cols, safe_gs, gpr, 0u, 0u);
        }
        return;
    }

    uint32_t blocks = (rows + 3u) / 4u;
    if (quant_mode == PRISM_METAL_QUANT_NVFP4_E2M1) {
        ck_gemv_nvfp4_4w<<<blocks, 128, 0, stream>>>(
            d_x, w_ptr, s_ptr, d_dummy_bias, d_y, rows, cols, safe_gs, gpr, 0u, 0u, 0u);
    } else {
        uint32_t is_ue8m0 = (quant_mode == PRISM_METAL_QUANT_FP8_UE8M0) ? 1u : 0u;
        ck_gemv_fp8_4w<<<blocks, 128, 0, stream>>>(
            d_x, w_ptr, s_ptr, d_dummy_bias, d_y, rows, cols, safe_gs, gpr, is_ue8m0, 0u, 0u);
    }
}

/* Pure device-side rotating-slot GEMV microbench using CUDA Events (zero per-iter H2D/D2H or WDDM sync).
 * Returns 0 on success, -2 when requested quant_mode/format is unsupported on this GPU SM, -1 on error. */
extern "C" PRISM_HAL_EXPORT int prism_cuda_bench_gemv_kernel(
    const PrismCudaGemvBenchSpec* spec,
    PrismCudaGemvBenchResult* out_result
) {
    if (!spec || !out_result || !spec->sample_weight_slot || !spec->x_vec) {
        return -1;
    }
    out_result->measured_gbps = 0.0;
    out_result->avg_us = 0.0;
    out_result->bytes_per_iter = 0ull;

    if (spec->rows == 0u || spec->cols == 0u || spec->slot_weight_bytes == 0u ||
        spec->num_slots == 0u || spec->measure_iters == 0u) {
        return -1;
    }
    if (spec->slot_scale_bytes > 0u && !spec->sample_scale_slot) {
        return -1;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        dev = 0;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return -1;
    }
    int sm_arch = prop.major * 10 + prop.minor;

    uint32_t ggml_kind = 0u;
    switch (spec->quant_mode) {
        case PRISM_METAL_QUANT_GGML:
            if (!cg_bench_resolve_ggml_kind(spec->ggml_type, &ggml_kind)) {
                return -2;
            }
            break;
        case PRISM_METAL_QUANT_W4_HADAMARD_128:
        case PRISM_METAL_QUANT_W8:
            if (spec->slot_scale_bytes == 0u || !spec->sample_scale_slot) {
                return -1;
            }
            break;
        case PRISM_METAL_QUANT_FP8_E4M3:
        case PRISM_METAL_QUANT_FP8_UE8M0:
            if (sm_arch < 89) return -2;
            if (spec->slot_scale_bytes == 0u || !spec->sample_scale_slot) return -1;
            break;
        case PRISM_METAL_QUANT_NVFP4_E2M1:
            if (sm_arch < 120) return -2;
            if (spec->slot_scale_bytes == 0u || !spec->sample_scale_slot) return -1;
            break;
        default:
            return -2;
    }

    if (spec->quant_mode == PRISM_METAL_QUANT_GGML) {
        PRISM_MUTEX_LOCK(&g_cg_mutex);
        int iq_ok = cg_ensure_iq_tables_uploaded_unlocked();
        PRISM_MUTEX_UNLOCK(&g_cg_mutex);
        if (!iq_ok) return -1;
    }

    const size_t w_stride = (((size_t)spec->slot_weight_bytes + 255ull) / 256ull) * 256ull;
    const size_t s_stride = (spec->slot_scale_bytes > 0u)
        ? ((((size_t)spec->slot_scale_bytes + 255ull) / 256ull) * 256ull)
        : 0ull;
    const size_t w_pool_bytes = w_stride * (size_t)spec->num_slots;
    const size_t s_pool_bytes = s_stride * (size_t)spec->num_slots;
    const size_t x_bytes = (size_t)spec->cols * sizeof(float);
    const size_t y_bytes = (size_t)spec->rows * sizeof(float);
    const size_t xq_bytes = (((size_t)spec->cols + 255ull) / 256ull) * 256ull;
    const size_t xs_bytes = (((size_t)spec->cols / 64ull) + 4ull) * sizeof(float);
    const size_t xds_bytes = (((size_t)spec->cols >> 5) + 4ull) * sizeof(float2);

    uint8_t* d_w_pool = NULL;
    uint8_t* d_s_pool = NULL;
    float* d_x = NULL;
    float* d_y = NULL;
    float* d_dummy_bias = NULL;
    int8_t* d_xq = NULL;
    float* d_xs = NULL;
    float2* d_xds = NULL;
    cudaStream_t bench_stream = NULL;
    cudaEvent_t ev_start = NULL;
    cudaEvent_t ev_end = NULL;
    int rc = -1;

    if (cudaMalloc((void**)&d_w_pool, w_pool_bytes) != cudaSuccess ||
        (s_pool_bytes > 0ull && cudaMalloc((void**)&d_s_pool, s_pool_bytes) != cudaSuccess) ||
        cudaMalloc((void**)&d_x, x_bytes) != cudaSuccess ||
        cudaMalloc((void**)&d_y, y_bytes) != cudaSuccess ||
        cudaMalloc((void**)&d_dummy_bias, 4u * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_xq, xq_bytes) != cudaSuccess ||
        cudaMalloc((void**)&d_xs, xs_bytes) != cudaSuccess ||
        cudaMalloc((void**)&d_xds, xds_bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&bench_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev_start) != cudaSuccess ||
        cudaEventCreate(&ev_end) != cudaSuccess) {
        goto cleanup;
    }

    if (cudaMemsetAsync(d_dummy_bias, 0, 4u * sizeof(float), bench_stream) != cudaSuccess ||
        cudaMemsetAsync(d_y, 0, y_bytes, bench_stream) != cudaSuccess ||
        cudaMemcpyAsync(d_x, spec->x_vec, x_bytes, cudaMemcpyHostToDevice, bench_stream) != cudaSuccess) {
        goto cleanup;
    }
    for (uint32_t s = 0u; s < spec->num_slots; ++s) {
        if (cudaMemcpyAsync(
                d_w_pool + (size_t)s * w_stride,
                spec->sample_weight_slot,
                (size_t)spec->slot_weight_bytes,
                cudaMemcpyHostToDevice,
                bench_stream) != cudaSuccess) {
            goto cleanup;
        }
        if (s_pool_bytes > 0ull) {
            if (cudaMemcpyAsync(
                    d_s_pool + (size_t)s * s_stride,
                    spec->sample_scale_slot,
                    (size_t)spec->slot_scale_bytes,
                    cudaMemcpyHostToDevice,
                    bench_stream) != cudaSuccess) {
                goto cleanup;
            }
        }
    }

    for (uint32_t it = 0u; it < spec->warmup_iters; ++it) {
        uint32_t slot = it % spec->num_slots;
        const uint8_t* w_ptr = d_w_pool + (size_t)slot * w_stride;
        const uint8_t* s_ptr = d_s_pool ? (d_s_pool + (size_t)slot * s_stride) : NULL;
        cg_bench_launch_one_iter(
            bench_stream, spec->quant_mode, ggml_kind, spec->rows, spec->cols, spec->group_size,
            d_x, d_xq, d_xs, d_xds, w_ptr, s_ptr, d_dummy_bias, d_y);
    }
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(bench_stream) != cudaSuccess) {
        fprintf(stderr, "[prism_hal_cuda] bench_gemv warmup failed: mode=%u ggml=%u err=%s\n",
                spec->quant_mode, spec->ggml_type, cudaGetErrorString(cudaGetLastError()));
        goto cleanup;
    }

    if (cudaEventRecord(ev_start, bench_stream) != cudaSuccess) {
        goto cleanup;
    }
    for (uint32_t it = 0u; it < spec->measure_iters; ++it) {
        uint32_t slot = (spec->warmup_iters + it) % spec->num_slots;
        const uint8_t* w_ptr = d_w_pool + (size_t)slot * w_stride;
        const uint8_t* s_ptr = d_s_pool ? (d_s_pool + (size_t)slot * s_stride) : NULL;
        cg_bench_launch_one_iter(
            bench_stream, spec->quant_mode, ggml_kind, spec->rows, spec->cols, spec->group_size,
            d_x, d_xq, d_xs, d_xds, w_ptr, s_ptr, d_dummy_bias, d_y);
    }
    if (cudaGetLastError() != cudaSuccess ||
        cudaEventRecord(ev_end, bench_stream) != cudaSuccess ||
        cudaEventSynchronize(ev_end) != cudaSuccess) {
        fprintf(stderr, "[prism_hal_cuda] bench_gemv measure failed: mode=%u ggml=%u err=%s\n",
                spec->quant_mode, spec->ggml_type, cudaGetErrorString(cudaGetLastError()));
        goto cleanup;
    }

    {
        float y0 = 0.0f;
        cudaError_t cpy_err = cudaMemcpy(&y0, d_y, sizeof(float), cudaMemcpyDeviceToHost);
        if (cpy_err != cudaSuccess || !std::isfinite(y0)) {
            fprintf(stderr, "[prism_hal_cuda] bench_gemv output invalid: mode=%u ggml=%u err=%s y0=%g\n",
                    spec->quant_mode, spec->ggml_type, cudaGetErrorString(cpy_err), (double)y0);
            goto cleanup;
        }
        float elapsed_ms = 0.0f;
        if (cudaEventElapsedTime(&elapsed_ms, ev_start, ev_end) == cudaSuccess &&
            elapsed_ms > 0.0f && std::isfinite(elapsed_ms)) {
            uint64_t bytes_per_iter = (uint64_t)spec->slot_weight_bytes
                + (uint64_t)spec->slot_scale_bytes
                + ((uint64_t)spec->rows + (uint64_t)spec->cols) * (uint64_t)sizeof(float);
            double secs = (double)elapsed_ms * 1e-3;
            double total_bytes = (double)bytes_per_iter * (double)spec->measure_iters;
            double gbps = (total_bytes / secs) / 1e9;
            double avg_us = ((double)elapsed_ms * 1000.0) / (double)spec->measure_iters;
            if (std::isfinite(gbps) && gbps > 0.0 && std::isfinite(avg_us) && avg_us > 0.0) {
                out_result->measured_gbps = gbps;
                out_result->avg_us = avg_us;
                out_result->bytes_per_iter = bytes_per_iter;
                rc = 0;
            }
        }
    }

cleanup:
    if (ev_end) cudaEventDestroy(ev_end);
    if (ev_start) cudaEventDestroy(ev_start);
    if (bench_stream) cudaStreamDestroy(bench_stream);
    if (d_xds) cudaFree(d_xds);
    if (d_xs) cudaFree(d_xs);
    if (d_xq) cudaFree(d_xq);
    if (d_dummy_bias) cudaFree(d_dummy_bias);
    if (d_y) cudaFree(d_y);
    if (d_x) cudaFree(d_x);
    if (d_s_pool) cudaFree(d_s_pool);
    if (d_w_pool) cudaFree(d_w_pool);
    (void)cudaGetLastError();
    return rc;
}

#endif /* PRISM_HAL_CUDA_DECODE_FLOOR_CUH */
