#ifndef PRISM_HAL_CUDA_GRAPH_DISPATCH_CUH
#define PRISM_HAL_CUDA_GRAPH_DISPATCH_CUH

#include "cuda_graph_upload.cuh"
#include "cuda_fa2_wy_sampling.cuh"

static int cg_sample_logits_fused(
    CudaGraphModel* m,
    const PrismMetalSampleParams* params,
    uint32_t* out_token,
    uint8_t* out_nan_flag
) {
    if (!m || m->capturing_graph || !m->buf_logits || !m->dummy_bias) return -1;
    return cg_sample_logits_fused_exec(
        m->stream, m->buf_logits, reinterpret_cast<const uint32_t*>(m->dummy_bias),
        m->cfg.vocab_size, params, out_token, out_nan_flag);
}

/* ==================== Chunked FP16 Dequant + cuBLASLt Prefill ==================== */

static void cg_dequant_chunk_to_f16(
    const CudaGraphModel* m,
    cudaStream_t stream,
    CgWeightSpec spec,
    const uint8_t* w,
    const void* s,
    __half* dst_f16,
    uint32_t row_off,
    uint32_t rows,
    uint32_t in_dim,
    uint32_t gs
) {
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        const CgRepackedTensor* rt = cg_repack_lookup(m, w);
        if (rt != NULL && rt->in_dim == in_dim && (size_t)row_off + rows <= rt->out_dim) {
            if (rt->active == CG_REPACK_KIND_Q4_K) {
                ck_dequant_repacked_q4_k_to_f16<<<(rows + 3u) / 4u, 128, 0, stream>>>(
                    rt->d_qs, (const __half2*)rt->d_sm, dst_f16, row_off, rows, in_dim);
                return;
            }
            if (rt->active == CG_REPACK_KIND_Q8_0) {
                ck_dequant_repacked_q8_0_to_f16<<<(rows + 3u) / 4u, 128, 0, stream>>>(
                    (const int8_t*)rt->d_qs, (const __half*)rt->d_sm, dst_f16, row_off, rows, in_dim, rt->sm_stride);
                return;
            }
            if (rt->active == CG_REPACK_KIND_Q6_K) {
                ck_dequant_repacked_q6_k_to_f16<<<(rows + 3u) / 4u, 128, 0, stream>>>(
                    (const int8_t*)rt->d_qs, (const __half*)rt->d_sm, dst_f16, row_off, rows, in_dim);
                return;
            }
            if (rt->active == CG_REPACK_KIND_Q5_K) {
                ck_dequant_repacked_q5_k_to_f16<<<(rows + 3u) / 4u, 128, 0, stream>>>(
                    rt->d_qs, (const __half2*)rt->d_sm, dst_f16, row_off, rows, in_dim);
                return;
            }
            if (rt->active == CG_REPACK_KIND_Q4_0) {
                ck_dequant_repacked_q4_0_to_f16<<<(rows + 3u) / 4u, 128, 0, stream>>>(
                    rt->d_qs, (const __half*)rt->d_sm, dst_f16, row_off, rows, in_dim, rt->sm_stride);
                return;
            }
        }
    }
    if (cg_is_repack_sentinel(m, w)) {
        fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
        return;
    }
    size_t row_bytes = cg_spec_row_bytes(spec, in_dim);
    const uint8_t* w_ptr = w + (size_t)row_off * row_bytes;
    uint32_t gpr = gs ? ((in_dim + gs - 1u) / gs) : 0u;
    size_t s_elem = cg_spec_scale_elem_size(spec);
    const void* s_ptr = (s && gpr && s_elem) ? (const void*)((const uint8_t*)s + (size_t)row_off * gpr * s_elem) : NULL;

    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        ck_dequant_ggml_to_f16<<<(rows + 3u) / 4u, 128, 0, stream>>>(
            spec.ggml_kind, w_ptr, dst_f16, rows, in_dim, row_bytes);
    } else if (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) {
        uint32_t blks = (uint32_t)((((size_t)rows * in_dim >> 1) + 255ull) / 256ull);
        ck_dequant_w4_to_f16<<<blks, 256, 0, stream>>>(w_ptr, (const __half*)s_ptr, dst_f16, rows, in_dim, gs, gpr);
    } else if (spec.mode == PRISM_METAL_QUANT_W8) {
        uint32_t blks = (uint32_t)((((size_t)rows * in_dim >> 1) + 255ull) / 256ull);
        ck_dequant_w8_to_f16<<<blks, 256, 0, stream>>>((const int8_t*)w_ptr, (const __half*)s_ptr, dst_f16, rows, in_dim, gs, gpr);
    } else if (spec.mode == PRISM_METAL_QUANT_NVFP4_E2M1) {
        ck_dequant_nvfp4_to_f16<<<(rows + 3u) / 4u, 128, 0, stream>>>(
            w_ptr, s_ptr, dst_f16, rows, in_dim, gs, gpr, 0u);
    } else {
        ck_dequant_fp8_to_f16<<<(rows + 3u) / 4u, 128, 0, stream>>>(
            w_ptr, s_ptr, dst_f16, rows, in_dim, gs, gpr,
            (spec.mode == PRISM_METAL_QUANT_FP8_UE8M0) ? 1u : 0u);
    }
}

static int cg_cublaslt_fp8_prefill(
    CudaGraphModel* m,
    CgWeightSpec spec,
    const float* x,
    const uint8_t* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t gs,
    uint32_t add_residual,
    uint32_t batch_size
) {
    if (m->sm_arch < 89) return 0;
    if (spec.mode != PRISM_METAL_QUANT_FP8_E4M3 && spec.mode != PRISM_METAL_QUANT_FP8_UE8M0) return 0;
    if (gs > 0u && gs < in_dim) return 0;
    if (batch_size < 16u || out_dim == 0u || in_dim == 0u) return 0;
    if ((out_dim & 15u) != 0u || (in_dim & 15u) != 0u || (batch_size & 15u) != 0u) return 0;
    if (!x || !w || !y || !m->buf_tc_x_f16 || !m->buf_tc_amax || !m->buf_tc_scale_w || !m->buf_tc_scale_x) return 0;

    uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(m->buf_tc_x_f16);
    if ((((uintptr_t)w) & 15u) != 0u || (((uintptr_t)y) & 15u) != 0u || (((uintptr_t)x_fp8) & 15u) != 0u) return 0;
    size_t x_elems = (size_t)batch_size * in_dim;
    if (x_elems > m->buf_tc_x_cap * 2u) return 0;

    int use_tmp = (s != NULL && add_residual != 0u) ? 1 : 0;
    float* matmul_y = y;
    if (use_tmp) {
        if (!m->buf_tc_w_f16 || ((((uintptr_t)m->buf_tc_w_f16) & 15u) != 0u)) return 0;
        if ((size_t)batch_size * out_dim * 2u > m->buf_tc_w_cap) return 0;
        matmul_y = reinterpret_cast<float*>(m->buf_tc_w_f16);
    }

    ensure_cublaslt_loaded();
    if (!g_cublaslt.ready) return 0;

    const CgCublasLtCacheEntry* entry = cg_cublaslt_cache_get(
        &m->cublas_cache, out_dim, in_dim, batch_size, out_dim,
        PRISM_CUDA_R_8F_E4M3, PRISM_CUDA_R_8F_E4M3, PRISM_CUBLAS_COMPUTE_32F,
        m->buf_tc_scale_w, m->buf_tc_scale_x);
    if (!entry) return 0;

    ck_fp8_amax_stage1<<<64, 256, 0, m->stream>>>(x, m->buf_tc_amax, x_elems);
    uint32_t q_blocks = (uint32_t)(((x_elems + 3ull) / 4ull + 255ull) / 256ull);
    ck_fp8_quantize_f32_to_e4m3<<<q_blocks, 256, 0, m->stream>>>(
        x, m->buf_tc_amax, x_fp8, m->buf_tc_scale_x, m->buf_tc_scale_w, x_elems);

    float alpha = 1.0f;
    float beta = (s == NULL && add_residual != 0u) ? 1.0f : 0.0f;
    if (g_cublaslt.matmul(
            g_cublaslt.handle, entry->op_desc,
            &alpha,
            w, entry->a_desc,
            x_fp8, entry->b_desc,
            &beta,
            matmul_y, entry->c_desc,
            matmul_y, entry->c_desc,
            &entry->algo,
            g_cublaslt.workspace, g_cublaslt.workspace_bytes,
            m->stream) != 0) {
        return 0;
    }

    size_t total = (size_t)batch_size * out_dim;
    if (s != NULL) {
        uint32_t is_ue8m0 = (spec.mode == PRISM_METAL_QUANT_FP8_UE8M0) ? 1u : 0u;
        ck_fp8_apply_row_scale_bias<<<(uint32_t)((total + 255ull) / 256ull), 256, 0, m->stream>>>(
            y, matmul_y, s, b, out_dim, batch_size, is_ue8m0, add_residual);
    } else if (b != NULL) {
        ck_add_bias_batch<<<(uint32_t)((total + 255ull) / 256ull), 256, 0, m->stream>>>(y, b, out_dim, batch_size);
    }
    return 1;
}

static int cg_cublaslt_prefill_spec(
    CudaGraphModel* m,
    CgWeightSpec spec,
    const float* x,
    const uint8_t* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual,
    uint32_t batch_size
) {
    uint32_t gs = m->cfg.group_size;
    if (cg_cublaslt_fp8_prefill(m, spec, x, w, s, b, y, out_dim, in_dim, gs, add_residual, batch_size)) {
        return 1;
    }
    /* Preserve M=1..=8 row-level batch invariance; engage FP16 cuBLASLt prefill for M > 8. */
    if (batch_size <= 8u || out_dim == 0u || in_dim == 0u || !m->buf_tc_w_f16 || !m->buf_tc_x_f16) return 0;
    if ((spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || spec.mode == PRISM_METAL_QUANT_W8) && (in_dim & 1u) != 0u) return 0;
    if (cg_spec_has_scales(spec) && (gs == 0u || !s)) return 0;
    size_t x_elems = (size_t)batch_size * in_dim;
    if (x_elems > m->buf_tc_x_cap) return 0;
    uint32_t max_rows = (uint32_t)(m->buf_tc_w_cap / (size_t)in_dim);
    if (max_rows == 0u) return 0;
    uint32_t chunk_rows = (out_dim <= max_rows) ? out_dim : (max_rows & ~3u);
    if (chunk_rows == 0u) return 0;

    ensure_cublaslt_loaded();
    if (!g_cublaslt.ready) return 0;

    uint32_t tail_rows = out_dim % chunk_rows;
    int need_tail = (tail_rows > 0u && tail_rows != chunk_rows);
    const CgCublasLtCacheEntry* e_main = cg_cublaslt_cache_get(
        &m->cublas_cache, chunk_rows, in_dim, batch_size, out_dim,
        PRISM_CUDA_R_16F, PRISM_CUDA_R_16F, PRISM_CUBLAS_COMPUTE_32F, NULL, NULL);
    if (!e_main) return 0;
    const CgCublasLtCacheEntry* e_tail = need_tail
        ? cg_cublaslt_cache_get(
            &m->cublas_cache, tail_rows, in_dim, batch_size, out_dim,
            PRISM_CUDA_R_16F, PRISM_CUDA_R_16F, PRISM_CUBLAS_COMPUTE_32F, NULL, NULL)
        : NULL;
    if (need_tail && !e_tail) return 0;

    uint32_t x_blocks = (uint32_t)(((x_elems + 3ull) / 4ull + 255ull) / 256ull);
    ck_f32_to_f16_vec<<<x_blocks, 256, 0, m->stream>>>(x, m->buf_tc_x_f16, x_elems);
    float alpha = 1.0f;
    float beta = add_residual ? 1.0f : 0.0f;
    size_t ws_bytes = g_cublaslt.workspace_bytes;
    int ok = 1;
    for (uint32_t row_off = 0u; row_off < out_dim; row_off += chunk_rows) {
        uint32_t rem = out_dim - row_off;
        uint32_t cur_rows = (rem < chunk_rows) ? rem : chunk_rows;
        const CgCublasLtCacheEntry* cur = (cur_rows != chunk_rows) ? e_tail : e_main;
        cg_dequant_chunk_to_f16(m, m->stream, spec, w, s, m->buf_tc_w_f16, row_off, cur_rows, in_dim, gs);
        if (g_cublaslt.matmul(
                g_cublaslt.handle, cur->op_desc, &alpha,
                m->buf_tc_w_f16, cur->a_desc,
                m->buf_tc_x_f16, cur->b_desc, &beta,
                y + row_off, cur->c_desc,
                y + row_off, cur->c_desc,
                &cur->algo,
                g_cublaslt.workspace, ws_bytes, m->stream) != 0) {
            ok = 0;
            break;
        }
    }
    if (ok && b) {
        size_t total = (size_t)batch_size * out_dim;
        ck_add_bias_batch<<<(uint32_t)((total + 255ull) / 256ull), 256, 0, m->stream>>>(y, b, out_dim, batch_size);
    }
    return ok;
}

/* ==================== Unified Spec GEMV / GEMM / LM-Head Dispatch ==================== */

static inline int cg_ggml_supports_prequant_q8_1(uint32_t ggml_kind, uint32_t in_dim) {
    if (in_dim == 0u) return 0;
    switch (ggml_kind) {
        case CG_GGML_Q4_0:
        case CG_GGML_Q4_1:
        case CG_GGML_Q5_0:
        case CG_GGML_Q5_1:
        case CG_GGML_Q8_0:
        case CG_GGML_IQ4_NL:
        case CG_GGML_MXFP4:
            return ((in_dim & 31u) == 0u) ? 1 : 0;
        case CG_GGML_Q2_K:
        case CG_GGML_Q3_K:
        case CG_GGML_Q4_K:
        case CG_GGML_Q5_K:
        case CG_GGML_Q6_K:
        case CG_GGML_IQ4_XS:
            return ((in_dim & 255u) == 0u) ? 1 : 0;
        default:
            return 0;
    }
}

static inline int cg_spec_uses_ggml_q8_1(CgWeightSpec spec, uint32_t in_dim) {
    return (spec.mode == PRISM_METAL_QUANT_GGML && cg_ggml_supports_prequant_q8_1(spec.ggml_kind, in_dim)) ? 1 : 0;
}

#include "cuda_ggml_batch_dp4a.cuh"

static inline void cg_dispatch_ggml_gemv_ex(
    CudaGraphModel* m,
    uint32_t ggml_kind,
    const float* x,
    const uint8_t* w,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual,
    int* io_ggml_q8_ready
) {
    if (cg_try_launch_repacked_gemv(m, ggml_kind, x, w, b, y, out_dim, in_dim, add_residual, io_ggml_q8_ready)) {
        return;
    }
    if (cg_is_repack_sentinel(m, w)) {
        fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
        return;
    }
    const float* bias_ptr = b ? b : m->dummy_bias;
    uint32_t has_b = b ? 1u : 0u;
    size_t rb = cg_ggml_row_bytes(ggml_kind, in_dim);
    if (rb > 0u) {
        if (ggml_kind == CG_GGML_F16) {
            cg_launch_pdl_ex(m, dim3((out_dim + 7u) / 8u), dim3(128u), ck_gemv_ggml_f16_2r,
                             x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            return;
        }
        if (ggml_kind == CG_GGML_BF16) {
            cg_launch_pdl_ex(m, dim3((out_dim + 7u) / 8u), dim3(128u), ck_gemv_ggml_bf16_2r,
                             x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            return;
        }
        if (ggml_kind == CG_GGML_F32) {
            if (out_dim <= 512u) {
                cg_launch_pdl_ex(m, dim3((out_dim + 1u) / 2u), dim3(64u), ck_gemv_ggml_f32_1r,
                                 x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            } else {
                cg_launch_pdl_ex(m, dim3((out_dim + 7u) / 8u), dim3(128u), ck_gemv_ggml_f32_2r,
                                 x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
            }
            return;
        }
    }
    int can_dp4a = (m->buf_xq != NULL && m->buf_q8_1_ds != NULL && in_dim > 0u && in_dim <= m->buf_xq_cap);
    if (can_dp4a && cg_ggml_supports_prequant_q8_1(ggml_kind, in_dim)) {
        if (!io_ggml_q8_ready || *io_ggml_q8_ready == 0) {
            uint32_t n_blk32 = in_dim >> 5;
            uint32_t q_blocks = (n_blk32 + 3u) / 4u;
            cg_launch_pdl_ex(m, dim3(q_blocks), dim3(128u), ck_quantize_x_q8_1,
                             x, m->buf_xq, m->buf_q8_1_ds, in_dim);
            if (io_ggml_q8_ready) *io_ggml_q8_ready = 1;
        }
        uint32_t gemv_blocks = (out_dim + 3u) / 4u;
        switch (ggml_kind) {
            case CG_GGML_Q4_0:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q4_0_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_Q4_1:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q4_1_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_Q5_0:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q5_0_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_Q5_1:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q5_1_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_Q8_0:
                if (out_dim >= 1024u) {
                    cg_launch_pdl_ex(m, dim3((out_dim + 7u) / 8u), dim3(128u), ck_gemv_ggml_q8_0_dp4a_2r,
                                     m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                } else {
                    cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q8_0_dp4a,
                                     m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                }
                return;
            case CG_GGML_Q2_K:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q2_k_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_Q3_K:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q3_k_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_Q4_K:
                if (out_dim >= 1024u) {
                    cg_launch_pdl_ex(m, dim3((out_dim + 7u) / 8u), dim3(128u), ck_gemv_ggml_q4_k_dp4a_2r,
                                     m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                } else {
                    cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q4_k_dp4a,
                                     m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                }
                return;
            case CG_GGML_Q5_K:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q5_k_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_Q6_K:
                if (out_dim >= 1024u) {
                    cg_launch_pdl_ex(m, dim3((out_dim + 7u) / 8u), dim3(128u), ck_gemv_ggml_q6_k_dp4a_2r,
                                     m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                } else {
                    cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_q6_k_dp4a,
                                     m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                }
                return;
            case CG_GGML_IQ4_NL:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_iq4_nl_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_IQ4_XS:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_iq4_xs_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            case CG_GGML_MXFP4:
                cg_launch_pdl_ex(m, dim3(gemv_blocks), dim3(128u), ck_gemv_ggml_mxfp4_dp4a,
                                 m->buf_xq, m->buf_q8_1_ds, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
                return;
            default:
                break;
        }
    }
    ck_gemv_ggml_4w<<<(out_dim + 3u) / 4u, 128, 0, m->stream>>>(
        ggml_kind, x, w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual);
}

static inline void cg_dispatch_ggml_gemv(
    CudaGraphModel* m,
    uint32_t ggml_kind,
    const float* x,
    const uint8_t* w,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual
) {
    cg_dispatch_ggml_gemv_ex(m, ggml_kind, x, w, b, y, out_dim, in_dim, add_residual, NULL);
}

static inline void cg_launch_gemv_spec_ex(
    CudaGraphModel* m,
    CgWeightSpec spec,
    const float* x,
    const void* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual,
    int* io_ggml_q8_ready
) {
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        cg_dispatch_ggml_gemv_ex(m, spec.ggml_kind, x, (const uint8_t*)w, b, y, out_dim, in_dim, add_residual, io_ggml_q8_ready);
        return;
    }
    if (cg_is_repack_sentinel(m, w)) {
        fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
        return;
    }
    if (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || spec.mode == PRISM_METAL_QUANT_W8) {
        if (io_ggml_q8_ready) *io_ggml_q8_ready = 0;
        cg_launch_gemv(m, x, (const uint8_t*)w, (const __half*)s, b, y, out_dim, in_dim,
                       (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u, add_residual);
        return;
    }
    const float* bias_ptr = b ? b : m->dummy_bias;
    uint32_t has_b = b ? 1u : 0u;
    uint32_t gs = m->cfg.group_size;
    uint32_t gpr = (in_dim + gs - 1u) / gs;
    if (spec.mode == PRISM_METAL_QUANT_NVFP4_E2M1) {
        cg_launch_pdl_ex(m, dim3((out_dim + 3u) / 4u), dim3(128u), ck_gemv_nvfp4_4w,
                         x, (const uint8_t*)w, s, bias_ptr, y, out_dim, in_dim, gs, gpr, 0u, has_b, add_residual);
    } else {
        cg_launch_pdl_ex(m, dim3((out_dim + 3u) / 4u), dim3(128u), ck_gemv_fp8_4w,
                         x, (const uint8_t*)w, s, bias_ptr, y, out_dim, in_dim, gs, gpr,
                         (spec.mode == PRISM_METAL_QUANT_FP8_UE8M0) ? 1u : 0u, has_b, add_residual);
    }
}

static inline void cg_launch_gemv_spec(
    CudaGraphModel* m,
    CgWeightSpec spec,
    const float* x,
    const void* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual
) {
    cg_launch_gemv_spec_ex(m, spec, x, w, s, b, y, out_dim, in_dim, add_residual, NULL);
}

static inline void cg_launch_gemv_slot_ex(
    CudaGraphModel* m,
    CgWeightSpec spec,
    int q8_ready,
    int* io_ggml_q8_ready,
    const float* x_raw,
    const float* x_wht,
    const void* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual
) {
    if (spec.mode != PRISM_METAL_QUANT_GGML && cg_is_repack_sentinel(m, w)) {
        fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
        return;
    }
    int uses_wht = cg_spec_uses_wht(spec);
    if (q8_ready && uses_wht && cg_can_dp4a(m, out_dim, in_dim, spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128)) {
        if (cg_is_repack_sentinel(m, w)) {
            fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
            return;
        }
        cg_launch_gemv_prequant(m, (const uint8_t*)w, (const __half*)s, b, y, out_dim, in_dim,
                                (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u, add_residual);
        return;
    }
    cg_launch_gemv_spec_ex(m, spec, uses_wht ? x_wht : x_raw, w, s, b, y, out_dim, in_dim, add_residual, io_ggml_q8_ready);
}

static inline void cg_launch_gemv_slot(
    CudaGraphModel* m,
    CgWeightSpec spec,
    int q8_ready,
    const float* x_raw,
    const float* x_wht,
    const void* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual
) {
    cg_launch_gemv_slot_ex(m, spec, q8_ready, NULL, x_raw, x_wht, w, s, b, y, out_dim, in_dim, add_residual);
}

static inline void cg_launch_gemm_batch_spec_ex(
    CudaGraphModel* m,
    CgWeightSpec spec,
    const float* x,
    const void* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual,
    uint32_t batch_size,
    int* io_ggml_q8_batch_ready
) {
    if (batch_size <= 1u) {
        cg_launch_gemv_spec(m, spec, x, w, s, b, y, out_dim, in_dim, add_residual);
        return;
    }
    if (spec.mode == PRISM_METAL_QUANT_GGML && batch_size <= CG_BATCH_DP4A_MAX_B) {
        if (cg_try_launch_repacked_gemm_batch(
                m, spec.ggml_kind, x, (const uint8_t*)w, b, y, out_dim, in_dim,
                add_residual, batch_size, io_ggml_q8_batch_ready)) {
            return;
        }
        if (cg_is_repack_sentinel(m, w)) {
            fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
            return;
        }
        if (cg_dispatch_ggml_batch_dp4a_ex(
                m, spec.ggml_kind, x, (const uint8_t*)w, b, y, out_dim, in_dim,
                add_residual, batch_size, io_ggml_q8_batch_ready)) {
            return;
        }
    }
    if (spec.mode != PRISM_METAL_QUANT_GGML && cg_is_repack_sentinel(m, w)) {
        fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
        return;
    }
    if (spec.mode == PRISM_METAL_QUANT_W8 && batch_size <= 16u &&
        cg_can_dp4a(m, out_dim, in_dim, 0u)) {
        uint32_t gpr = (in_dim + m->cfg.group_size - 1u) / m->cfg.group_size;
        const float* bias_ptr = b ? b : m->dummy_bias;
        uint32_t has_b = b ? 1u : 0u;
        ck_quantize_q8_64<<<dim3(in_dim >> 6, batch_size), 32, 0, m->stream>>>(x, m->buf_xq, m->buf_xs, in_dim);
        if (batch_size <= 8u) {
            dim3 grid((out_dim + 7u) / 8u, 1u);
            ck_gemm_w8_dp4a_batch<<<grid, 128, 0, m->stream>>>(
                m->buf_xq, m->buf_xs, (const int8_t*)w, (const __half*)s, bias_ptr, y,
                out_dim, in_dim, gpr, has_b, add_residual, batch_size);
        } else {
            dim3 grid((out_dim + 3u) / 4u, 1u);
            ck_gemm_w8_dp4a_batch16<<<grid, 128, 0, m->stream>>>(
                m->buf_xq, m->buf_xs, (const int8_t*)w, (const __half*)s, bias_ptr, y,
                out_dim, in_dim, gpr, has_b, add_residual, batch_size);
        }
        return;
    }
    if (cg_cublaslt_prefill_spec(m, spec, x, (const uint8_t*)w, s, b, y, out_dim, in_dim, add_residual, batch_size)) {
        return;
    }
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        if (cg_try_launch_repacked_gemm_batch(
                m, spec.ggml_kind, x, (const uint8_t*)w, b, y, out_dim, in_dim,
                add_residual, batch_size, io_ggml_q8_batch_ready)) {
            return;
        }
    }
    if (cg_is_repack_sentinel(m, w)) {
        fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
        return;
    }
    if (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || spec.mode == PRISM_METAL_QUANT_W8) {
        cg_launch_gemm_batch(m, x, (const uint8_t*)w, (const __half*)s, b, y, out_dim, in_dim,
                             (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u, add_residual, batch_size);
        return;
    }
    const float* bias_ptr = b ? b : m->dummy_bias;
    uint32_t has_b = b ? 1u : 0u;
    dim3 grid((out_dim + 3u) / 4u, (batch_size + 7u) / 8u);
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        size_t rb = cg_ggml_row_bytes(spec.ggml_kind, in_dim);
        ck_gemm_ggml_batch<<<grid, 128, 0, m->stream>>>(
            spec.ggml_kind, x, (const uint8_t*)w, bias_ptr, y, out_dim, in_dim, rb, has_b, add_residual, batch_size);
        return;
    }
    uint32_t gs = m->cfg.group_size;
    uint32_t gpr = (in_dim + gs - 1u) / gs;
    if (spec.mode == PRISM_METAL_QUANT_NVFP4_E2M1) {
        ck_gemm_nvfp4_batch<<<grid, 128, 0, m->stream>>>(
            x, (const uint8_t*)w, s, bias_ptr, y, out_dim, in_dim, gs, gpr, 0u, has_b, add_residual, batch_size);
    } else {
        ck_gemm_fp8_batch<<<grid, 128, 0, m->stream>>>(
            x, (const uint8_t*)w, s, bias_ptr, y, out_dim, in_dim, gs, gpr,
            (spec.mode == PRISM_METAL_QUANT_FP8_UE8M0) ? 1u : 0u, has_b, add_residual, batch_size);
    }
}

static inline void cg_launch_gemm_batch_spec(
    CudaGraphModel* m,
    CgWeightSpec spec,
    const float* x,
    const void* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual,
    uint32_t batch_size
) {
    cg_launch_gemm_batch_spec_ex(m, spec, x, w, s, b, y, out_dim, in_dim, add_residual, batch_size, NULL);
}

static inline void cg_launch_gemm_batch_slot_ex(
    CudaGraphModel* m,
    CgWeightSpec spec,
    int* io_ggml_q8_batch_ready,
    const float* x_raw,
    const float* x_wht,
    const void* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual,
    uint32_t batch_size
) {
    if (spec.mode != PRISM_METAL_QUANT_GGML && cg_is_repack_sentinel(m, w)) {
        fprintf(stderr, "[prism_hal_cuda] FATAL: sentinel reached raw fallback kernel\n");
        return;
    }
    int uses_wht = cg_spec_uses_wht(spec);
    cg_launch_gemm_batch_spec_ex(
        m, spec, uses_wht ? x_wht : x_raw, w, s, b, y, out_dim, in_dim, add_residual, batch_size,
        uses_wht ? NULL : io_ggml_q8_batch_ready);
}

static inline void cg_launch_gemm_batch_slot(
    CudaGraphModel* m,
    CgWeightSpec spec,
    const float* x_raw,
    const float* x_wht,
    const void* w,
    const void* s,
    const float* b,
    float* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t add_residual,
    uint32_t batch_size
) {
    cg_launch_gemm_batch_slot_ex(m, spec, NULL, x_raw, x_wht, w, s, b, y, out_dim, in_dim, add_residual, batch_size);
}

static inline int cg_has_separate_lm_head(const CudaGraphModel* m) {
    return (m && m->has_separate_lm_head && m->lm_head_w &&
            (!cg_spec_has_scales(m->lm_head_spec) || m->lm_head_s)) ? 1 : 0;
}

static inline void cg_launch_lm_head_single_ex(CudaGraphModel* m, int ggml_q8_ready) {
    uint32_t h = m->cfg.hidden_size;
    if (cg_has_separate_lm_head(m)) {
        int q8r = ggml_q8_ready;
        cg_launch_gemv_spec_ex(m, m->lm_head_spec, m->buf_norm, m->lm_head_w, m->lm_head_s, NULL, m->buf_logits, m->cfg.vocab_size, h, 0u, &q8r);
    } else if (m->embed_f16) {
        ck_gemv_f16_4w<<<(m->cfg.vocab_size + 7u) / 8u, 128, 0, m->stream>>>(m->buf_norm, m->embed_f16, m->buf_logits, m->cfg.vocab_size, h);
    }
}

static inline void cg_launch_lm_head_single(CudaGraphModel* m) {
    cg_launch_lm_head_single_ex(m, 0);
}

__global__ __launch_bounds__(128, 4) void ck_gemm_f16_lm_head_batch(
    const float* __restrict__ X,
    const __half* __restrict__ W_f16,
    float* __restrict__ Y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t batch_size
) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp;
    uint32_t b0 = blockIdx.y * 16u;
    if (row >= out_dim || b0 >= batch_size) return;
    uint32_t nb = ((batch_size - b0) < 16u) ? (batch_size - b0) : 16u;
    const __half* Wrow = W_f16 + (size_t)row * in_dim;

    float acc[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    if ((in_dim & 7u) == 0u && (((uintptr_t)Wrow) & 15u) == 0u && (((uintptr_t)X) & 15u) == 0u) {
        const uint4* W8 = reinterpret_cast<const uint4*>(Wrow);
        uint32_t in8 = in_dim >> 3;
        for (uint32_t i = lane; i < in8; i += 32u) {
            uint4 q = __ldg(&W8[i]);
            __half2 h2[4];
            memcpy(h2, &q, sizeof(h2));
            float2 a = __half22float2(h2[0]);
            float2 b = __half22float2(h2[1]);
            float2 c = __half22float2(h2[2]);
            float2 d = __half22float2(h2[3]);
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                if (t < nb) {
                    const float4* X4 = reinterpret_cast<const float4*>(X + (size_t)(b0 + t) * in_dim);
                    float4 xa = __ldg(&X4[i * 2u]);
                    float4 xb = __ldg(&X4[i * 2u + 1u]);
                    acc[t] += a.x * xa.x + a.y * xa.y + b.x * xa.z + b.y * xa.w
                            + c.x * xb.x + c.y * xb.y + d.x * xb.z + d.y * xb.w;
                }
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            float wv = __half2float(__ldg(&Wrow[i]));
            #pragma unroll
            for (uint32_t t = 0u; t < 16u; ++t) {
                if (t < nb) {
                    acc[t] = fmaf(wv, __ldg(&X[(size_t)(b0 + t) * in_dim + i]), acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < 16u; ++t) {
        if (t < nb) {
            float s = cg_warp_sum(acc[t]);
            if (lane == 0u) {
                Y[(size_t)(b0 + t) * out_dim + row] = s;
            }
        }
    }
}

static inline void cg_launch_lm_head_batch(
    CudaGraphModel* m,
    const float* x_in,
    float* y_out,
    uint32_t batch_size
) {
    uint32_t h = m->cfg.hidden_size;
    if (cg_has_separate_lm_head(m)) {
        cg_launch_gemm_batch_spec(
            m, m->lm_head_spec, x_in, m->lm_head_w, m->lm_head_s, NULL,
            y_out, m->cfg.vocab_size, h, 0u, batch_size);
    } else if (m->embed_f16 && batch_size <= 1u) {
        ck_gemv_f16_4w<<<(m->cfg.vocab_size + 7u) / 8u, 128, 0, m->stream>>>(
            x_in, m->embed_f16, y_out, m->cfg.vocab_size, h);
    } else if (m->embed_f16) {
        if (batch_size >= 8u && m->buf_tc_x_f16 != NULL &&
            (size_t)batch_size * h <= m->buf_tc_x_cap) {
            ensure_cublaslt_loaded();
            if (g_cublaslt.ready) {
                const CgCublasLtCacheEntry* entry = cg_cublaslt_cache_get(
                    &m->cublas_cache, m->cfg.vocab_size, h, batch_size, m->cfg.vocab_size,
                    PRISM_CUDA_R_16F, PRISM_CUDA_R_16F, PRISM_CUBLAS_COMPUTE_32F, NULL, NULL);
                if (entry) {
                    size_t x_elems = (size_t)batch_size * h;
                    uint32_t x_blocks = (uint32_t)(((x_elems + 3ull) / 4ull + 255ull) / 256ull);
                    ck_f32_to_f16_vec<<<x_blocks, 256, 0, m->stream>>>(x_in, m->buf_tc_x_f16, x_elems);
                    float alpha = 1.0f;
                    float beta = 0.0f;
                    if (g_cublaslt.matmul(
                            g_cublaslt.handle, entry->op_desc, &alpha,
                            m->embed_f16, entry->a_desc,
                            m->buf_tc_x_f16, entry->b_desc, &beta,
                            y_out, entry->c_desc,
                            y_out, entry->c_desc,
                            &entry->algo,
                            g_cublaslt.workspace, g_cublaslt.workspace_bytes,
                            m->stream) == 0) {
                        return;
                    }
                }
            }
        }
        dim3 grid((m->cfg.vocab_size + 3u) / 4u, (batch_size + 15u) / 16u);
        ck_gemm_f16_lm_head_batch<<<grid, 128, 0, m->stream>>>(
            x_in, m->embed_f16, y_out, m->cfg.vocab_size, h, batch_size);
    }
}

static inline void cg_launch_act_mul(
    CudaGraphModel* m,
    const float* g_ptr,
    const float* u_ptr,
    float* dst,
    uint32_t inter_dim,
    uint32_t d_wht,
    uint32_t interleaved_inter,
    uint32_t batch_size,
    float swiglu_limit
) {
    uint32_t n = interleaved_inter ? inter_dim : (batch_size * inter_dim);
    uint32_t y_dim = interleaved_inter ? batch_size : 1u;
    if (d_wht == 128u && (n & 127u) == 0u) {
        ck_act_mul_wht<<<dim3(n / 128u, y_dim), 32, 0, m->stream>>>(
            g_ptr, u_ptr, dst, n, 128u, m->cfg.act_kind, interleaved_inter, swiglu_limit);
    } else if (d_wht > 1u && (n % d_wht) == 0u) {
        ck_act_mul_wht<<<dim3(n / d_wht, y_dim), d_wht >= 64u ? 64u : 32u, 0, m->stream>>>(
            g_ptr, u_ptr, dst, n, d_wht, m->cfg.act_kind, interleaved_inter, swiglu_limit);
    } else {
        ck_act_mul_wht<<<dim3((n + 255u) / 256u, y_dim), 256, 0, m->stream>>>(
            g_ptr, u_ptr, dst, n, 1u, m->cfg.act_kind, interleaved_inter, swiglu_limit);
    }
}

static inline void cg_prep_norm_inputs_ex(
    CudaGraphModel* m,
    const float* x_in,
    const float* norm_w,
    uint32_t h,
    uint32_t h_wht,
    uint32_t batch_size,
    int need_raw,
    int need_wht,
    int try_fused_q8,
    int try_ggml_q8,
    const float** out_raw,
    const float** out_wht,
    int* out_q8_ready,
    int* out_ggml_q8_ready
) {
    float eps = m->cfg.rms_norm_eps;
    *out_q8_ready = 0;
    if (out_ggml_q8_ready) *out_ggml_q8_ready = 0;
    if (need_wht && !need_raw) {
        if (try_fused_q8 && batch_size == 1u) {
            cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_wht128_q8,
                             x_in, norm_w, m->buf_norm, m->buf_xq, m->buf_xs, h, eps);
            *out_q8_ready = 1;
        } else {
            cg_launch_pdl_ex(m, dim3(batch_size), dim3(256u), ck_rmsnorm_wht,
                             x_in, norm_w, m->buf_norm, h, eps, h_wht);
        }
        *out_raw = m->buf_norm;
        *out_wht = m->buf_norm;
        return;
    }
    if (need_raw && !need_wht) {
        if (try_ggml_q8 && batch_size == 1u && out_ggml_q8_ready &&
            m->buf_xq && m->buf_q8_1_ds && h <= m->buf_xq_cap && (h & 31u) == 0u) {
            cg_launch_pdl_ex(m, dim3(1u), dim3(256u), ck_rmsnorm_q8_1,
                             x_in, norm_w, m->buf_norm, m->buf_xq, m->buf_q8_1_ds, h, eps);
            *out_ggml_q8_ready = 1;
        } else {
            cg_launch_pdl_ex(m, dim3(batch_size), dim3(256u), ck_rmsnorm_wht,
                             x_in, norm_w, m->buf_norm, h, eps, 1u);
        }
        *out_raw = m->buf_norm;
        *out_wht = m->buf_norm;
        return;
    }
    cg_launch_pdl_ex(m, dim3(batch_size), dim3(256u), ck_rmsnorm_wht,
                     x_in, norm_w, m->buf_norm_raw, h, eps, 1u);
    uint32_t total = batch_size * h;
    if (h_wht > 1u) {
        uint32_t tg = (h_wht == 128u) ? 32u : ((h_wht >= 64u) ? 64u : 32u);
        ck_copy_wht<<<total / h_wht, tg, 0, m->stream>>>(m->buf_norm_raw, m->buf_norm, total, h_wht);
    } else {
        ck_copy_wht<<<(total + 255u) / 256u, 256, 0, m->stream>>>(m->buf_norm_raw, m->buf_norm, total, 1u);
    }
    *out_raw = m->buf_norm_raw;
    *out_wht = m->buf_norm;
}

static inline void cg_prep_norm_inputs(
    CudaGraphModel* m,
    const float* x_in,
    const float* norm_w,
    uint32_t h,
    uint32_t h_wht,
    uint32_t batch_size,
    int need_raw,
    int need_wht,
    int try_fused_q8,
    const float** out_raw,
    const float** out_wht,
    int* out_q8_ready
) {
    cg_prep_norm_inputs_ex(m, x_in, norm_w, h, h_wht, batch_size, need_raw, need_wht,
                           try_fused_q8, 0, out_raw, out_wht, out_q8_ready, NULL);
}

static inline int cg_host_stage_acquire_chunk(CudaGraphModel* m, uint32_t* out_chunk) {
    if (!m || !m->d_host_stage_gu_w || m->host_stage_ring_cap == 0u) return 0;
    uint32_t c = m->host_stage_cursor % m->host_stage_ring_cap;
    m->host_stage_cursor = (c + 1u) % m->host_stage_ring_cap;
    if (m->host_stage_events[c]) {
        (void)cudaEventSynchronize(m->host_stage_events[c]);
    }
    if (m->host_stage_copy_events[c]) {
        (void)cudaEventSynchronize(m->host_stage_copy_events[c]);
    }
    *out_chunk = c;
    return 1;
}

static inline void cg_host_stage_copy_into_chunk(
    CudaGraphModel* m,
    const CudaLayerState* lb,
    uint32_t chunk_idx,
    uint32_t local_slot,
    uint32_t eid,
    size_t gu_w_e,
    size_t gu_s_e,
    size_t dn_w_e,
    size_t dn_s_e
) {
    size_t base_gu_w = (size_t)chunk_idx * (2u * m->host_stage_gu_w_stride) + (size_t)local_slot * gu_w_e;
    size_t base_dn_w = (size_t)chunk_idx * (2u * m->host_stage_dn_w_stride) + (size_t)local_slot * dn_w_e;
    memcpy(m->h_host_stage_gu_w + base_gu_w, (const uint8_t*)lb->moe_host_gu_w + (size_t)eid * gu_w_e, gu_w_e);
    memcpy(m->h_host_stage_dn_w + base_dn_w, (const uint8_t*)lb->moe_host_dn_w + (size_t)eid * dn_w_e, dn_w_e);
    if (gu_s_e > 0u && m->h_host_stage_gu_s && lb->moe_host_gu_s) {
        size_t base_gu_s = (size_t)chunk_idx * (2u * m->host_stage_gu_s_stride) + (size_t)local_slot * gu_s_e;
        memcpy((uint8_t*)m->h_host_stage_gu_s + base_gu_s, (const uint8_t*)lb->moe_host_gu_s + (size_t)eid * gu_s_e, gu_s_e);
    }
    if (dn_s_e > 0u && m->h_host_stage_dn_s && lb->moe_host_dn_s) {
        size_t base_dn_s = (size_t)chunk_idx * (2u * m->host_stage_dn_s_stride) + (size_t)local_slot * dn_s_e;
        memcpy((uint8_t*)m->h_host_stage_dn_s + base_dn_s, (const uint8_t*)lb->moe_host_dn_s + (size_t)eid * dn_s_e, dn_s_e);
    }
}

__global__ void ck_fill_resident_ggml_descs(
    const uint32_t* __restrict__ top_idx,
    CgExtExpertExecDesc* __restrict__ descs,
    const uint8_t* __restrict__ gate_up_all,
    const uint8_t* __restrict__ down_all,
    const float* __restrict__ gate_bias_all,
    const float* __restrict__ up_bias_all,
    const float* __restrict__ down_bias_all,
    uint32_t gu_ggml_kind,
    uint32_t dn_ggml_kind,
    uint32_t interleaved_gate_up,
    size_t gu_row_bytes,
    size_t dn_row_bytes,
    uint32_t mi,
    uint32_t h,
    uint32_t tk
) {
    uint32_t k = threadIdx.x;
    if (k >= tk) return;
    uint32_t eid = top_idx[k];
    CgExtExpertExecDesc d;
    d.gate_w = gate_up_all + (size_t)eid * (size_t)(2u * mi) * gu_row_bytes;
    d.up_w = d.gate_w;
    d.down_w = down_all + (size_t)eid * (size_t)h * dn_row_bytes;
    d.gate_bias = gate_bias_all ? (gate_bias_all + (size_t)eid * mi) : NULL;
    d.up_bias = up_bias_all ? (up_bias_all + (size_t)eid * mi) : NULL;
    d.down_bias = down_bias_all ? (down_bias_all + (size_t)eid * h) : NULL;
    d.gate_ggml_kind = gu_ggml_kind;
    d.up_ggml_kind = gu_ggml_kind;
    d.down_ggml_kind = dn_ggml_kind;
    d.split_gate_up = 0u;
    d.interleaved_gate_up = interleaved_gate_up;
    d.gate_row_bytes = gu_row_bytes;
    d.up_row_bytes = gu_row_bytes;
    d.down_row_bytes = dn_row_bytes;
    descs[k] = d;
}

__global__ void ck_fill_cached_ggml_descs(
    const uint32_t* __restrict__ top_idx,
    const int32_t* __restrict__ slot_map,
    CgExtExpertExecDesc* __restrict__ descs,
    const uint8_t* __restrict__ vram_gate_up,
    const uint8_t* __restrict__ vram_down,
    const uint8_t* __restrict__ host_gate_up,
    const uint8_t* __restrict__ host_down,
    const float* __restrict__ gate_bias_all,
    const float* __restrict__ up_bias_all,
    const float* __restrict__ down_bias_all,
    uint32_t gu_ggml_kind,
    uint32_t dn_ggml_kind,
    uint32_t interleaved_gate_up,
    size_t gu_row_bytes,
    size_t dn_row_bytes,
    uint32_t mi,
    uint32_t h,
    uint32_t tk
) {
    uint32_t k = threadIdx.x;
    if (k >= tk) return;
    uint32_t eid = top_idx[k];
    int32_t slot = slot_map[k];
    const uint8_t* gu_base = (slot >= 0) ? vram_gate_up : host_gate_up;
    const uint8_t* dn_base = (slot >= 0) ? vram_down : host_down;
    uint32_t idx = (slot >= 0)
        ? (uint32_t)slot
        : ((slot <= -2) ? (uint32_t)(-slot - 2) : eid);
    CgExtExpertExecDesc d;
    d.gate_w = gu_base + (size_t)idx * (size_t)(2u * mi) * gu_row_bytes;
    d.up_w = d.gate_w;
    d.down_w = dn_base + (size_t)idx * (size_t)h * dn_row_bytes;
    d.gate_bias = gate_bias_all ? (gate_bias_all + (size_t)eid * mi) : NULL;
    d.up_bias = up_bias_all ? (up_bias_all + (size_t)eid * mi) : NULL;
    d.down_bias = down_bias_all ? (down_bias_all + (size_t)eid * h) : NULL;
    d.gate_ggml_kind = gu_ggml_kind;
    d.up_ggml_kind = gu_ggml_kind;
    d.down_ggml_kind = dn_ggml_kind;
    d.split_gate_up = 0u;
    d.interleaved_gate_up = interleaved_gate_up;
    d.gate_row_bytes = gu_row_bytes;
    d.up_row_bytes = gu_row_bytes;
    d.down_row_bytes = dn_row_bytes;
    descs[k] = d;
}

/* ==================== Global VRAM GGML Hot Expert LRU Pool (External Tiered MoE) ==================== */

static inline size_t cg_ext_align256(size_t n) {
    return (n + 255u) & ~(size_t)255u;
}

static inline uint64_t cg_ext_make_key(uint32_t layer_idx, uint32_t expert_id) {
    return ((uint64_t)layer_idx << 32) | (uint64_t)expert_id;
}

static inline uint32_t cg_ext_hash(uint64_t k, uint32_t mask) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

static inline int32_t cg_ext_hash_find(const CudaGraphModel* m, uint64_t key) {
    if (!m->ext_hash_keys || !m->ext_hash_slots || m->ext_hash_cap == 0u || key == UINT64_MAX) return -1;
    uint32_t mask = m->ext_hash_cap - 1u;
    uint32_t idx = cg_ext_hash(key, mask);
    for (uint32_t step = 0u; step < m->ext_hash_cap; ++step) {
        uint64_t k = m->ext_hash_keys[idx];
        if (k == UINT64_MAX) return -1;
        if (k == key) return m->ext_hash_slots[idx];
        idx = (idx + 1u) & mask;
    }
    return -1;
}

static inline void cg_ext_hash_insert(CudaGraphModel* m, uint64_t key, int32_t slot) {
    uint32_t mask = m->ext_hash_cap - 1u;
    uint32_t idx = cg_ext_hash(key, mask);
    for (uint32_t step = 0u; step < m->ext_hash_cap; ++step) {
        uint64_t k = m->ext_hash_keys[idx];
        if (k == UINT64_MAX || k == key) {
            m->ext_hash_keys[idx] = key;
            m->ext_hash_slots[idx] = slot;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static inline void cg_ext_hash_remove(CudaGraphModel* m, uint64_t key) {
    if (!m->ext_hash_keys || !m->ext_hash_slots || m->ext_hash_cap == 0u || key == UINT64_MAX) return;
    uint32_t mask = m->ext_hash_cap - 1u;
    uint32_t pos = cg_ext_hash(key, mask);
    uint32_t step = 0u;
    for (; step < m->ext_hash_cap; ++step) {
        uint64_t k = m->ext_hash_keys[pos];
        if (k == UINT64_MAX) return;
        if (k == key) break;
        pos = (pos + 1u) & mask;
    }
    if (step >= m->ext_hash_cap) return;
    uint32_t i = pos;
    uint32_t j = pos;
    for (uint32_t s = 0u; s < m->ext_hash_cap; ++s) {
        j = (j + 1u) & mask;
        uint64_t kj = m->ext_hash_keys[j];
        if (kj == UINT64_MAX) {
            m->ext_hash_keys[i] = UINT64_MAX;
            m->ext_hash_slots[i] = -1;
            break;
        }
        uint32_t r = cg_ext_hash(kj, mask);
        if (((i - r) & mask) < ((j - r) & mask)) {
            m->ext_hash_keys[i] = kj;
            m->ext_hash_slots[i] = m->ext_hash_slots[j];
            i = j;
        }
    }
}

static inline void cg_ext_lru_move_front(CudaGraphModel* m, int32_t s) {
    if (s < 0 || (uint32_t)s >= m->ext_pool_num_slots || m->ext_lru_head == s) return;
    int32_t p = m->ext_pool_slots[s].lru_prev;
    int32_t n = m->ext_pool_slots[s].lru_next;
    if (p >= 0) m->ext_pool_slots[p].lru_next = n;
    if (n >= 0) m->ext_pool_slots[n].lru_prev = p;
    if (m->ext_lru_tail == s) m->ext_lru_tail = p;
    m->ext_pool_slots[s].lru_prev = -1;
    m->ext_pool_slots[s].lru_next = m->ext_lru_head;
    if (m->ext_lru_head >= 0) m->ext_pool_slots[m->ext_lru_head].lru_prev = s;
    m->ext_lru_head = s;
    if (m->ext_lru_tail < 0) m->ext_lru_tail = s;
}

static inline void cg_ext_lru_touch(CudaGraphModel* m, int32_t s, uint64_t pin_step) {
    m->ext_pool_slots[s].pin_step = pin_step;
    cg_ext_lru_move_front(m, s);
}

static inline int32_t cg_ext_lru_alloc_slot(CudaGraphModel* m, uint64_t key, uint64_t pin_step) {
    int32_t cand = m->ext_lru_tail;
    while (cand >= 0 && m->ext_pool_slots[cand].pin_step == pin_step) {
        cand = m->ext_pool_slots[cand].lru_prev;
    }
    if (cand < 0) return -1;
    uint64_t old_key = m->ext_pool_slots[cand].key;
    if (old_key != UINT64_MAX) {
        cg_ext_hash_remove(m, old_key);
    }
    m->ext_pool_slots[cand].key = key;
    m->ext_pool_slots[cand].pin_step = pin_step;
    cg_ext_hash_insert(m, key, cand);
    cg_ext_lru_move_front(m, cand);
    return cand;
}

static inline int cg_ext_ensure_copy_sync(CudaGraphModel* m) {
    if (!m->copy_stream) (void)cudaStreamCreateWithFlags(&m->copy_stream, cudaStreamNonBlocking);
    if (!m->copy_done_event) (void)cudaEventCreateWithFlags(&m->copy_done_event, cudaEventDisableTiming);
    if (!m->router_ready_event) (void)cudaEventCreateWithFlags(&m->router_ready_event, cudaEventDisableTiming);
    return (m->copy_stream && m->copy_done_event && m->router_ready_event) ? 1 : 0;
}

static inline int cg_ext_wait_router_on_copy(CudaGraphModel* m) {
    return (cudaEventRecord(m->router_ready_event, m->stream) == cudaSuccess &&
            cudaStreamWaitEvent(m->copy_stream, m->router_ready_event, 0) == cudaSuccess);
}

static int cg_ext_fetch_and_upload_misses(
    CudaGraphModel* m,
    uint32_t layer_idx,
    const CudaLayerState* lb,
    uint32_t miss_n,
    int32_t* out_slots,
    int skip_stream_wait = 0,
    int defer_stream_wait_event = 0
) {
    if (!m || !lb || !m->ext_moe_fetch_fn || miss_n == 0u || miss_n > 256u || !out_slots) {
        return -1;
    }
    if (m->ext_moe_prefetch_async_fn) {
        (void)m->ext_moe_prefetch_async_fn(m->ext_moe_user_ctx, layer_idx, m->h_ext_miss_ids, miss_n, 0u);
    }
    if (m->ext_moe_fetch_fn(m->ext_moe_user_ctx, layer_idx, m->h_ext_miss_ids, miss_n, m->h_ext_miss_slices) != 0) {
        return -1;
    }

    uint32_t h = m->cfg.hidden_size;
    uint32_t mi = m->cfg.moe_inter_dim;
    uint32_t split = (lb->moe_split_gate_up != 0u) ? 1u : 0u;
    uint32_t g_rows = split ? mi : (2u * mi);
    uint32_t gk[256], uk[256], dk[256];
    size_t g_bytes[256], u_bytes[256], d_bytes[256];
    size_t total_copy = 0u;

    for (uint32_t i = 0u; i < miss_n; ++i) {
        const PrismExternalExpertSlice* sl = &m->h_ext_miss_slices[i];
        if (!sl->gate_ptr || !sl->down_ptr || (split && !sl->up_ptr)) {
            if (m->ext_moe_release_fn) m->ext_moe_release_fn(m->ext_moe_user_ctx);
            return -1;
        }
        if (!cg_ggml_kind_from_type_id_25(sl->gate_ggml_type, &gk[i]) ||
            !cg_ggml_kind_from_type_id_25(sl->down_ggml_type, &dk[i])) {
            if (m->ext_moe_release_fn) m->ext_moe_release_fn(m->ext_moe_user_ctx);
            return -1;
        }
        uk[i] = gk[i];
        if (split && !cg_ggml_kind_from_type_id_25(sl->up_ggml_type, &uk[i])) {
            if (m->ext_moe_release_fn) m->ext_moe_release_fn(m->ext_moe_user_ctx);
            return -1;
        }
        size_t grb = cg_ggml_row_bytes_25(gk[i], h);
        size_t drb = cg_ggml_row_bytes_25(dk[i], mi);
        size_t urb = split ? cg_ggml_row_bytes_25(uk[i], h) : 0u;
        g_bytes[i] = grb * (size_t)g_rows;
        d_bytes[i] = drb * (size_t)h;
        u_bytes[i] = split ? (urb * (size_t)mi) : 0u;
        if (g_bytes[i] == 0u || d_bytes[i] == 0u || (split && u_bytes[i] == 0u) ||
            sl->gate_bytes < g_bytes[i] || sl->down_bytes < d_bytes[i] || (split && sl->up_bytes < u_bytes[i])) {
            if (m->ext_moe_release_fn) m->ext_moe_release_fn(m->ext_moe_user_ctx);
            return -1;
        }
        size_t aligned_sum = cg_ext_align256(g_bytes[i]) + (split ? cg_ext_align256(u_bytes[i]) : 0u) + cg_ext_align256(d_bytes[i]);
        if (aligned_sum > m->ext_slot_total_bytes) {
            if (m->ext_moe_release_fn) m->ext_moe_release_fn(m->ext_moe_user_ctx);
            return -1;
        }
        total_copy += g_bytes[i] + u_bytes[i] + d_bytes[i];
    }

    int use_stage = (m->h_ext_stage_buf != NULL && total_copy <= m->ext_stage_cap) ? 1 : 0;
    int async_copy = cg_ext_ensure_copy_sync(m);
    cudaStream_t xfer = async_copy ? m->copy_stream : m->stream;
    if (async_copy && !skip_stream_wait &&
        ((use_stage && cudaStreamSynchronize(m->copy_stream) != cudaSuccess) ||
         !cg_ext_wait_router_on_copy(m))) {
        if (m->ext_moe_release_fn) m->ext_moe_release_fn(m->ext_moe_user_ctx);
        return -1;
    }
    size_t stage_off = 0u;
    cudaError_t err = cudaSuccess;

    for (uint32_t i = 0u; i < miss_n; ++i) {
        uint64_t key = cg_ext_make_key(layer_idx, m->h_ext_miss_ids[i]);
        int32_t s = cg_ext_lru_alloc_slot(m, key, m->ext_step_seq);
        if (s < 0) {
            if (m->ext_moe_release_fn) m->ext_moe_release_fn(m->ext_moe_user_ctx);
            return -1;
        }
        out_slots[i] = s;
        CgExtVramSlot* slot = &m->ext_pool_slots[s];
        size_t ga = cg_ext_align256(g_bytes[i]);
        size_t ua = split ? cg_ext_align256(u_bytes[i]) : 0u;
        slot->dev_gate = slot->dev_base;
        slot->dev_up = split ? (slot->dev_base + ga) : NULL;
        slot->dev_down = slot->dev_base + ga + ua;
        slot->gate_ggml_kind = gk[i];
        slot->up_ggml_kind = uk[i];
        slot->down_ggml_kind = dk[i];

        const PrismExternalExpertSlice* sl = &m->h_ext_miss_slices[i];
        const uint8_t* src_g = sl->gate_ptr;
        const uint8_t* src_u = sl->up_ptr;
        const uint8_t* src_d = sl->down_ptr;
        if (use_stage) {
            uint8_t* dst_g = m->h_ext_stage_buf + stage_off;
            memcpy(dst_g, src_g, g_bytes[i]);
            src_g = dst_g;
            stage_off += g_bytes[i];
            if (split) {
                uint8_t* dst_u = m->h_ext_stage_buf + stage_off;
                memcpy(dst_u, src_u, u_bytes[i]);
                src_u = dst_u;
                stage_off += u_bytes[i];
            }
            uint8_t* dst_d = m->h_ext_stage_buf + stage_off;
            memcpy(dst_d, src_d, d_bytes[i]);
            src_d = dst_d;
            stage_off += d_bytes[i];
        }
        err = cudaMemcpyAsync(slot->dev_gate, src_g, g_bytes[i], cudaMemcpyHostToDevice, xfer);
        if (err == cudaSuccess && split) {
            err = cudaMemcpyAsync(slot->dev_up, src_u, u_bytes[i], cudaMemcpyHostToDevice, xfer);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(slot->dev_down, src_d, d_bytes[i], cudaMemcpyHostToDevice, xfer);
        }
        if (err != cudaSuccess) break;
    }

    cudaError_t sync_err = cudaSuccess;
    if (async_copy && err == cudaSuccess) {
        if (!use_stage) {
            sync_err = cudaEventRecord(m->copy_done_event, m->copy_stream);
            if (sync_err == cudaSuccess) sync_err = cudaEventSynchronize(m->copy_done_event);
            if (sync_err == cudaSuccess && !defer_stream_wait_event) {
                sync_err = cudaStreamWaitEvent(m->stream, m->copy_done_event, 0);
            }
        } else if (!defer_stream_wait_event) {
            sync_err = cudaEventRecord(m->copy_done_event, m->copy_stream);
            if (sync_err == cudaSuccess) sync_err = cudaStreamWaitEvent(m->stream, m->copy_done_event, 0);
        }
    } else if (err == cudaSuccess && !use_stage) {
        sync_err = cudaStreamSynchronize(m->stream);
    }
    if (m->ext_moe_release_fn) {
        m->ext_moe_release_fn(m->ext_moe_user_ctx);
    }
    return (err == cudaSuccess && sync_err == cudaSuccess) ? 0 : -1;
}

typedef struct CgExtTokenAsyncState {
    int async_copy;
    int has_lookahead;
    uint32_t next_layer_idx;
} CgExtTokenAsyncState;

typedef struct CgExtBatchAsyncState {
    int async_copy;
} CgExtBatchAsyncState;

static inline int cg_ext_launch_lookahead_router_token(
    CudaGraphModel* m,
    const CudaLayerState* lb,
    const float* r_in,
    uint32_t* out_next_layer_idx
) {
    if (out_next_layer_idx) *out_next_layer_idx = UINT32_MAX;
    if (!m || !lb || !r_in || m->capturing_graph) return 0;
    if (!m->ext_moe_prefetch_async_fn ||
        !m->d_lookahead_logits || !m->d_lookahead_top_idx ||
        !m->d_lookahead_top_w || !m->h_lookahead_top_idx_pinned) {
        return 0;
    }
    uint32_t next_l = lb->next_ext_moe_layer_idx;
    if (next_l == UINT32_MAX || next_l >= m->cfg.num_layers) return 0;
    const CudaLayerState* next_lb = &m->layers[next_l];
    if (!next_lb->moe_router_proj_f16) return 0;
    PrismMetalModelConfig c = m->cfg;
    uint32_t ne = c.moe_num_experts;
    uint32_t tk = c.moe_top_k;
    uint32_t h = c.hidden_size;
    if (ne == 0u || ne > 1024u || tk == 0u || tk > 16u) return 0;
    uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
    ck_gemv_f16_4w<<<(ne + 7u) / 8u, 128, 0, m->stream>>>(
        r_in, next_lb->moe_router_proj_f16, m->d_lookahead_logits, ne, h);
    if (next_lb->moe_router_linear_bias) {
        ck_add_bias_batch<<<(ne + 255u) / 256u, 256, 0, m->stream>>>(
            m->d_lookahead_logits, next_lb->moe_router_linear_bias, ne, 1u);
    }
    if (ne > 256u) {
        ck_sparse_router_topk_large<<<1, 32, 0, m->stream>>>(
            m->d_lookahead_logits, next_lb->moe_router_bias, next_lb->moe_per_expert_scale,
            m->d_lookahead_top_idx, m->d_lookahead_top_w, ne, tk, next_lb->eff_moe_mode, no_norm_tk);
    } else {
        ck_sparse_router_topk<<<1, 32, 0, m->stream>>>(
            m->d_lookahead_logits, next_lb->moe_router_bias, next_lb->moe_per_expert_scale,
            m->d_lookahead_top_idx, m->d_lookahead_top_w, ne, tk, next_lb->eff_moe_mode, no_norm_tk);
    }
    if (out_next_layer_idx) *out_next_layer_idx = next_l;
    return 1;
}

/* Phase 1 of Dual-Stream External Tiered MoE (single token):
 * Optionally launches lightweight L+1 lookahead router into isolated scratch, records
 * router_ready_event on m->stream, and queues non-blocking D2H on m->copy_stream so
 * m->stream can immediately execute shared_expert in parallel with CPU + NVMe/RAM + PCIe H2D. */
static int cg_ext_moe_token_begin_d2h(
    CudaGraphModel* m,
    const CudaLayerState* lb,
    const float* lookahead_r_in,
    CgExtTokenAsyncState* st
) {
    if (!m || !lb || !st || m->capturing_graph || !m->ext_moe_fetch_fn) return -1;
    uint32_t tk = m->cfg.moe_top_k;
    if (tk == 0u || tk > 16u || m->ext_pool_num_slots < tk || !m->h_moe_top_idx ||
        !m->h_ext_descs || !m->d_ext_descs || !m->h_ext_miss_ids || !m->h_ext_miss_slices) {
        return -1;
    }
    st->async_copy = 0;
    st->has_lookahead = 0;
    st->next_layer_idx = UINT32_MAX;
    if (lookahead_r_in != NULL) {
        st->has_lookahead = cg_ext_launch_lookahead_router_token(m, lb, lookahead_r_in, &st->next_layer_idx);
    }
    st->async_copy = cg_ext_ensure_copy_sync(m);
    if (st->async_copy) {
        if (!cg_ext_wait_router_on_copy(m)) return -1;
        if (cudaMemcpyAsync(m->h_moe_top_idx, m->buf_moe_top_idx, (size_t)tk * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, m->copy_stream) != cudaSuccess) {
            return -1;
        }
        if (st->has_lookahead &&
            cudaMemcpyAsync(m->h_lookahead_top_idx_pinned, m->d_lookahead_top_idx,
                            (size_t)tk * sizeof(uint32_t), cudaMemcpyDeviceToHost, m->copy_stream) != cudaSuccess) {
            return -1;
        }
        if (cudaEventRecord(m->copy_done_event, m->copy_stream) != cudaSuccess) {
            return -1;
        }
    }
    return 0;
}

/* Phase 2 of Dual-Stream External Tiered MoE (single token):
 * Syncs ONLY copy_done_event (never stalls for shared_expert on m->stream!), dispatches L+1
 * speculative prefetch first, fetches & uploads L exact misses + descriptors on copy_stream,
 * then orders m->stream via cudaStreamWaitEvent and launches routed expert kernels. */
static int cg_ext_moe_token_finish_and_launch(
    CudaGraphModel* m,
    uint32_t layer_idx,
    const CudaLayerState* lb,
    const CgExtTokenAsyncState* st,
    const float* exp_in_f32,
    float* out_dst
) {
    if (!m || !lb || !st || m->capturing_graph) return -1;
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t mi = c.moe_inter_dim;
    uint32_t tk = c.moe_top_k;
    uint32_t ne = c.moe_num_experts;
    cudaStream_t xfer = st->async_copy ? m->copy_stream : m->stream;

    if (st->async_copy) {
        if (cudaEventSynchronize(m->copy_done_event) != cudaSuccess) return -1;
    } else {
        if (cudaMemcpyAsync(m->h_moe_top_idx, m->buf_moe_top_idx, (size_t)tk * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess) {
            return -1;
        }
        if (st->has_lookahead &&
            cudaMemcpyAsync(m->h_lookahead_top_idx_pinned, m->d_lookahead_top_idx,
                            (size_t)tk * sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream) != cudaSuccess) {
            return -1;
        }
        if (cudaStreamSynchronize(m->stream) != cudaSuccess) return -1;
    }

    if (st->has_lookahead && m->ext_moe_prefetch_async_fn &&
        st->next_layer_idx != UINT32_MAX && m->h_lookahead_top_idx_pinned) {
        uint32_t la_ids[16];
        uint32_t n_la = 0u;
        for (uint32_t k = 0u; k < tk; ++k) {
            uint32_t eid = m->h_lookahead_top_idx_pinned[k];
            if (eid >= ne) eid = 0u;
            if (cg_ext_hash_find(m, cg_ext_make_key(st->next_layer_idx, eid)) >= 0) continue;
            int dup = 0;
            for (uint32_t j = 0u; j < n_la; ++j) {
                if (la_ids[j] == eid) { dup = 1; break; }
            }
            if (!dup && n_la < 16u) la_ids[n_la++] = eid;
        }
        if (n_la > 0u) {
            (void)m->ext_moe_prefetch_async_fn(m->ext_moe_user_ctx, st->next_layer_idx, la_ids, n_la, 1u);
        }
    }

    m->ext_step_seq++;
    int32_t active_slots[16];
    uint32_t miss_n = 0u;
    uint64_t local_hits = 0ull;
    uint64_t local_misses = 0ull;

    for (uint32_t k = 0u; k < tk; ++k) {
        uint32_t eid = m->h_moe_top_idx[k];
        if (eid >= ne) eid = 0u;
        m->h_moe_top_idx[k] = eid;
        uint64_t key = cg_ext_make_key(layer_idx, eid);
        int32_t slot = cg_ext_hash_find(m, key);
        if (slot >= 0) {
            cg_ext_lru_touch(m, slot, m->ext_step_seq);
            active_slots[k] = slot;
            local_hits++;
        } else {
            int32_t found_miss = -1;
            for (uint32_t mi_i = 0u; mi_i < miss_n; ++mi_i) {
                if (m->h_ext_miss_ids[mi_i] == eid) {
                    found_miss = (int32_t)mi_i;
                    break;
                }
            }
            if (found_miss < 0) {
                found_miss = (int32_t)miss_n;
                m->h_ext_miss_ids[miss_n++] = eid;
            }
            active_slots[k] = -1 - found_miss;
            local_misses++;
        }
    }

    if (miss_n > 0u) {
        int32_t miss_slots[16];
        /* When st->async_copy != 0, copy_done_event already proved L-1 completed on m->stream
         * and copy_stream is idle, so skip_stream_wait=1 keeps shared_expert overlapped! */
        if (cg_ext_fetch_and_upload_misses(
                m, layer_idx, lb, miss_n, miss_slots,
                st->async_copy ? 1 : 0, st->async_copy ? 1 : 0) != 0) {
            return -1;
        }
        for (uint32_t k = 0u; k < tk; ++k) {
            if (active_slots[k] < 0) {
                active_slots[k] = miss_slots[-1 - active_slots[k]];
            }
        }
    }
    if (m->h_moe_cache_stats) {
        m->h_moe_cache_stats[0] += local_hits;
        m->h_moe_cache_stats[1] += local_misses;
    }

    for (uint32_t k = 0u; k < tk; ++k) {
        uint32_t eid = m->h_moe_top_idx[k];
        const CgExtVramSlot* slot = &m->ext_pool_slots[active_slots[k]];
        CgExtExpertExecDesc d;
        d.gate_w = slot->dev_gate;
        d.up_w = lb->moe_split_gate_up ? slot->dev_up : slot->dev_gate;
        d.down_w = slot->dev_down;
        d.gate_bias = lb->moe_gate_bias ? (lb->moe_gate_bias + (size_t)eid * mi) : NULL;
        d.up_bias = lb->moe_up_bias ? (lb->moe_up_bias + (size_t)eid * mi) : NULL;
        d.down_bias = lb->moe_down_bias ? (lb->moe_down_bias + (size_t)eid * h) : NULL;
        d.gate_ggml_kind = slot->gate_ggml_kind;
        d.up_ggml_kind = lb->moe_split_gate_up ? slot->up_ggml_kind : slot->gate_ggml_kind;
        d.down_ggml_kind = slot->down_ggml_kind;
        d.split_gate_up = lb->moe_split_gate_up;
        d.interleaved_gate_up = lb->moe_interleaved_gate_up;
        d.gate_row_bytes = cg_ggml_row_bytes_25(d.gate_ggml_kind, h);
        d.up_row_bytes = cg_ggml_row_bytes_25(d.up_ggml_kind, h);
        d.down_row_bytes = cg_ggml_row_bytes_25(d.down_ggml_kind, mi);
        m->h_ext_descs[k] = d;
    }

    if (cudaMemcpyAsync(m->d_ext_descs, m->h_ext_descs, (size_t)tk * sizeof(CgExtExpertExecDesc),
                        cudaMemcpyHostToDevice, xfer) != cudaSuccess) return -1;
    if (st->async_copy && (cudaEventRecord(m->copy_done_event, m->copy_stream) != cudaSuccess ||
                           cudaStreamWaitEvent(m->stream, m->copy_done_event, 0) != cudaSuccess)) return -1;
    ck_moe_ggml_ext_gate_up<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
        exp_in_f32, m->d_ext_descs, m->buf_moe_act, mi, h, c.act_kind, c.swiglu_limit);
    ck_moe_ggml_ext_down_reduce<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
        m->buf_moe_act, m->d_ext_descs, m->buf_moe_top_w, out_dst, h, mi, tk);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static int cg_exec_external_tiered_moe_token(
    CudaGraphModel* m,
    uint32_t layer_idx,
    const CudaLayerState* lb,
    const float* exp_in_f32,
    float* out_dst,
    const float* lookahead_r_in = NULL
) {
    CgExtTokenAsyncState st;
    if (cg_ext_moe_token_begin_d2h(m, lb, lookahead_r_in, &st) != 0) {
        return -1;
    }
    return cg_ext_moe_token_finish_and_launch(m, layer_idx, lb, &st, exp_in_f32, out_dst);
}

/* Phase 1 of Dual-Stream External Tiered MoE (batch_size >= 2):
 * Runs batch router on m->stream and kicks off non-blocking D2H of top_idx/top_w on m->copy_stream
 * so m->stream can run shared_expert GEMM while CPU buckets experts & copy_stream uploads wave 0.
 * Returns 1 if ready for Phase 2, 0 if batch scratch unavailable (caller falls back), -1 on error. */
static int cg_ext_moe_batch_begin_d2h(
    CudaGraphModel* m,
    const CudaLayerState* lb,
    const float* n_raw,
    uint32_t batch_size,
    CgExtBatchAsyncState* st
) {
    if (!m || !lb || !st || m->capturing_graph) return -1;
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t ne = c.moe_num_experts;
    uint32_t tk = c.moe_top_k;
    uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
    uint32_t max_batch = (m->varlen_act_cap > CUDA_GRAPH_PREFILL_CHUNK)
        ? m->varlen_act_cap : CUDA_GRAPH_PREFILL_CHUNK;

    if (batch_size < 2u || batch_size > max_batch ||
        ne == 0u || ne > 1024u || tk == 0u || tk > 16u || m->ext_pool_num_slots < tk ||
        !m->h_moe_dispatch_counts || !m->h_moe_dispatch_offsets ||
        !m->h_moe_dispatch_cursor || !m->h_moe_dispatch_active_experts ||
        m->moe_dispatch_cap < ne) {
        return 0;
    }
    if (!m->ext_moe_fetch_fn || !m->h_ext_miss_ids || !m->h_ext_miss_slices) {
        return -1;
    }
    if (!m->buf_moe_batch_router || !m->buf_moe_batch_top_idx || !m->buf_moe_batch_top_w ||
        !m->h_moe_batch_top_idx || !m->h_moe_batch_top_w || !m->buf_moe_bucket_tok || !m->buf_moe_bucket_w ||
        !m->h_moe_bucket_tok || !m->h_moe_bucket_w || !m->buf_moe_batch_x ||
        !m->buf_moe_batch_gu || !m->buf_moe_batch_act || !m->buf_moe_batch_dn || !m->buf_moe_batch_out) {
        return 0;
    }

    ck_gemm_f16_batch<<<dim3((ne + 3u) / 4u, batch_size), 128, 0, m->stream>>>(
        n_raw, lb->moe_router_proj_f16, m->buf_moe_batch_router, ne, h, batch_size);
    if (lb->moe_router_linear_bias) {
        uint32_t total_r = batch_size * ne;
        ck_add_bias_batch<<<(total_r + 255u) / 256u, 256, 0, m->stream>>>(
            m->buf_moe_batch_router, lb->moe_router_linear_bias, ne, batch_size);
    }
    if (ne > 256u) {
        ck_sparse_router_topk_large<<<batch_size, 32, 0, m->stream>>>(
            m->buf_moe_batch_router, lb->moe_router_bias, lb->moe_per_expert_scale,
            m->buf_moe_batch_top_idx, m->buf_moe_batch_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
    } else {
        ck_sparse_router_topk<<<batch_size, 32, 0, m->stream>>>(
            m->buf_moe_batch_router, lb->moe_router_bias, lb->moe_per_expert_scale,
            m->buf_moe_batch_top_idx, m->buf_moe_batch_top_w, ne, tk, lb->eff_moe_mode, no_norm_tk);
    }

    st->async_copy = cg_ext_ensure_copy_sync(m);
    if (st->async_copy) {
        size_t bt_count = (size_t)batch_size * tk;
        if (!cg_ext_wait_router_on_copy(m) ||
            cudaMemcpyAsync(m->h_moe_batch_top_idx, m->buf_moe_batch_top_idx, bt_count * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, m->copy_stream) != cudaSuccess ||
            cudaMemcpyAsync(m->h_moe_batch_top_w, m->buf_moe_batch_top_w, bt_count * sizeof(float),
                            cudaMemcpyDeviceToHost, m->copy_stream) != cudaSuccess ||
            cudaEventRecord(m->copy_done_event, m->copy_stream) != cudaSuccess) {
            return -1;
        }
    }
    return 1;
}

static int cg_ext_moe_batch_finish_and_launch(
    CudaGraphModel* m,
    uint32_t layer_idx,
    const CudaLayerState* lb,
    const float* n_raw,
    const float* n_wht,
    uint32_t batch_size,
    float post_mlp_scalar,
    int dense_ran,
    const CgExtBatchAsyncState* st,
    float* custom_out_dst = NULL
) {
    if (!m || !lb || !st || m->capturing_graph) return -1;
    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t ne = c.moe_num_experts;
    uint32_t tk = c.moe_top_k;
    uint32_t mi = c.moe_inter_dim;
    float eps = c.rms_norm_eps;
    size_t bt_count = (size_t)batch_size * tk;
    cudaStream_t xfer = st->async_copy ? m->copy_stream : m->stream;

    if (st->async_copy) {
        if (cudaEventSynchronize(m->copy_done_event) != cudaSuccess) return -1;
    } else {
        if (cudaMemcpyAsync(m->h_moe_batch_top_idx, m->buf_moe_batch_top_idx, bt_count * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaMemcpyAsync(m->h_moe_batch_top_w, m->buf_moe_batch_top_w, bt_count * sizeof(float),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaStreamSynchronize(m->stream) != cudaSuccess) {
            return -1;
        }
    }

    uint32_t* counts = m->h_moe_dispatch_counts;
    uint32_t* offsets = m->h_moe_dispatch_offsets;
    uint32_t* cursor = m->h_moe_dispatch_cursor;
    uint32_t* active_experts = m->h_moe_dispatch_active_experts;
    memset(counts, 0, (size_t)ne * sizeof(uint32_t));
    for (size_t i = 0u; i < bt_count; ++i) {
        uint32_t eid = m->h_moe_batch_top_idx[i];
        if (eid >= ne) {
            eid = 0u;
            m->h_moe_batch_top_idx[i] = 0u;
        }
        counts[eid]++;
    }
    uint32_t n_active = 0u;
    uint32_t running_off = 0u;
    for (uint32_t e = 0u; e < ne; ++e) {
        offsets[e] = running_off;
        cursor[e] = running_off;
        if (counts[e] > 0u) {
            active_experts[n_active++] = e;
            running_off += counts[e];
        }
    }
    for (uint32_t b = 0u; b < batch_size; ++b) {
        for (uint32_t k = 0u; k < tk; ++k) {
            size_t idx = (size_t)b * tk + k;
            uint32_t eid = m->h_moe_batch_top_idx[idx];
            uint32_t pos_out = cursor[eid]++;
            m->h_moe_bucket_tok[pos_out] = b;
            m->h_moe_bucket_w[pos_out] = m->h_moe_batch_top_w[idx];
        }
    }

    if (cudaMemsetAsync(m->buf_moe_batch_out, 0, (size_t)batch_size * h * sizeof(float), m->stream) != cudaSuccess) {
        return -1;
    }
    int copy_stream_pending = 0;
    if (running_off > 0u) {
        if (cudaMemcpyAsync(m->buf_moe_bucket_tok, m->h_moe_bucket_tok, (size_t)running_off * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, xfer) != cudaSuccess ||
            cudaMemcpyAsync(m->buf_moe_bucket_w, m->h_moe_bucket_w, (size_t)running_off * sizeof(float),
                            cudaMemcpyHostToDevice, xfer) != cudaSuccess) {
            return -1;
        }
        if (st->async_copy) copy_stream_pending = 1;
    }

    const float* X_exp_all = cg_spec_uses_wht(lb->moe_gu_spec) ? n_wht : n_raw;
    uint32_t d_wht = (cg_spec_uses_wht(lb->moe_dn_spec) && lb->moe_down_wht > 1u && (mi % lb->moe_down_wht) == 0u)
        ? lb->moe_down_wht : 1u;
    uint32_t wave_cap = (m->ext_pool_num_slots < 256u) ? m->ext_pool_num_slots : 256u;

    for (uint32_t w0 = 0u; w0 < n_active; w0 += wave_cap) {
        uint32_t w1 = w0 + wave_cap;
        if (w1 > n_active) w1 = n_active;
        uint32_t wn = w1 - w0;
        m->ext_step_seq++;

        int32_t wave_slots[256];
        int32_t miss_slots[256];
        uint32_t miss_n = 0u;
        uint64_t wave_hits = 0ull;
        uint64_t wave_misses = 0ull;

        for (uint32_t wi = 0u; wi < wn; ++wi) {
            uint32_t eid = active_experts[w0 + wi];
            uint64_t key = cg_ext_make_key(layer_idx, eid);
            int32_t slot = cg_ext_hash_find(m, key);
            if (slot >= 0) {
                cg_ext_lru_touch(m, slot, m->ext_step_seq);
                wave_slots[wi] = slot;
                wave_hits++;
            } else {
                wave_slots[wi] = -1 - (int32_t)miss_n;
                m->h_ext_miss_ids[miss_n++] = eid;
                wave_misses++;
            }
        }
        if (miss_n > 0u) {
            int skip_wait = (w0 == 0u && st->async_copy) ? 1 : 0;
            if (cg_ext_fetch_and_upload_misses(m, layer_idx, lb, miss_n, miss_slots, skip_wait, 0) != 0) {
                return -1;
            }
            copy_stream_pending = 0;
            for (uint32_t wi = 0u; wi < wn; ++wi) {
                if (wave_slots[wi] < 0) {
                    wave_slots[wi] = miss_slots[-1 - wave_slots[wi]];
                }
            }
        } else if (copy_stream_pending) {
            if (cudaEventRecord(m->copy_done_event, m->copy_stream) != cudaSuccess ||
                cudaStreamWaitEvent(m->stream, m->copy_done_event, 0) != cudaSuccess) {
                return -1;
            }
            copy_stream_pending = 0;
        }
        if (m->h_moe_cache_stats) {
            m->h_moe_cache_stats[0] += wave_hits;
            m->h_moe_cache_stats[1] += wave_misses;
        }

        for (uint32_t wi = 0u; wi < wn; ++wi) {
            uint32_t eid = active_experts[w0 + wi];
            uint32_t count_e = counts[eid];
            if (count_e > batch_size) count_e = batch_size;
            uint32_t off_e = offsets[eid];
            const CgExtVramSlot* slot = &m->ext_pool_slots[wave_slots[wi]];
            const float* g_bias = lb->moe_gate_bias ? (lb->moe_gate_bias + (size_t)eid * mi) : NULL;
            const float* u_bias = lb->moe_up_bias ? (lb->moe_up_bias + (size_t)eid * mi) : NULL;
            const float* d_bias = lb->moe_down_bias ? (lb->moe_down_bias + (size_t)eid * h) : NULL;

            ck_moe_batch_gather<<<count_e, 256, 0, m->stream>>>(
                X_exp_all, m->buf_moe_bucket_tok + off_e, m->buf_moe_batch_x, count_e, h);

            CgWeightSpec g_sp = { PRISM_METAL_QUANT_GGML, slot->gate_ggml_kind };
            CgWeightSpec u_sp = { PRISM_METAL_QUANT_GGML, lb->moe_split_gate_up ? slot->up_ggml_kind : slot->gate_ggml_kind };
            CgWeightSpec d_sp = { PRISM_METAL_QUANT_GGML, slot->down_ggml_kind };

            if (lb->moe_split_gate_up != 0u) {
                cg_launch_gemm_batch_spec(
                    m, g_sp, m->buf_moe_batch_x, slot->dev_gate, NULL, NULL,
                    m->buf_moe_batch_gu, mi, h, 0u, count_e);
                cg_launch_gemm_batch_spec(
                    m, u_sp, m->buf_moe_batch_x, slot->dev_up, NULL, NULL,
                    m->buf_moe_batch_gu + (size_t)count_e * mi, mi, h, 0u, count_e);
                ck_moe_act_mul_rows_ext<<<dim3((mi + 255u) / 256u, count_e), 256, 0, m->stream>>>(
                    m->buf_moe_batch_gu, g_bias, u_bias, m->buf_moe_batch_act,
                    mi, count_e, 1u, 0u, c.act_kind, c.swiglu_limit);
            } else {
                cg_launch_gemm_batch_spec(
                    m, g_sp, m->buf_moe_batch_x, slot->dev_gate, NULL, NULL,
                    m->buf_moe_batch_gu, 2u * mi, h, 0u, count_e);
                ck_moe_act_mul_rows_ext<<<dim3((mi + 255u) / 256u, count_e), 256, 0, m->stream>>>(
                    m->buf_moe_batch_gu, g_bias, u_bias, m->buf_moe_batch_act,
                    mi, count_e, 0u, lb->moe_interleaved_gate_up, c.act_kind, c.swiglu_limit);
            }
            if (d_wht > 1u && (mi % d_wht) == 0u) {
                cg_launch_wht_inplace(m, m->buf_moe_batch_act, count_e * mi, d_wht);
            }
            cg_launch_gemm_batch_spec(
                m, d_sp, m->buf_moe_batch_act, slot->dev_down, NULL, d_bias,
                m->buf_moe_batch_dn, h, mi, 0u, count_e);
            ck_moe_batch_scatter_add<<<count_e, 256, 0, m->stream>>>(
                m->buf_moe_batch_dn, m->buf_moe_bucket_tok + off_e, m->buf_moe_bucket_w + off_e,
                m->buf_moe_batch_out, count_e, h);
        }
    }

    if (dense_ran) {
        if (lb->q4_shared_expert_gate) {
            ck_gated_shared_expert_add_f32<<<batch_size, 256, 0, m->stream>>>(
                n_raw, lb->q4_shared_expert_gate, m->buf_moe_accum, m->buf_moe_batch_out, h);
        } else {
            uint32_t total = batch_size * h;
            ck_vec_add_f32<<<(total + 255u) / 256u, 256, 0, m->stream>>>(
                m->buf_moe_batch_out, m->buf_moe_accum, m->buf_moe_batch_out, total);
        }
    }
    if (custom_out_dst != NULL) {
        uint32_t total = batch_size * h;
        if (cudaMemcpyAsync(custom_out_dst, m->buf_moe_batch_out, (size_t)total * sizeof(float),
                            cudaMemcpyDeviceToDevice, m->stream) != cudaSuccess) {
            return -1;
        }
    } else if (lb->mlp_post_norm) {
        ck_rmsnorm_add_residual<<<batch_size, 256, 0, m->stream>>>(
            m->buf_moe_batch_out, lb->mlp_post_norm, m->buf_x, h, eps, post_mlp_scalar, 1u);
    } else {
        uint32_t total = batch_size * h;
        ck_add_scaled_residual<<<(total + 255u) / 256u, 256, 0, m->stream>>>(
            m->buf_moe_batch_out, m->buf_x, total, post_mlp_scalar);
    }
    return (cudaGetLastError() == cudaSuccess) ? 1 : -1;
}

static int cg_exec_external_tiered_moe_batch(
    CudaGraphModel* m,
    uint32_t layer_idx,
    const CudaLayerState* lb,
    const float* n_raw,
    const float* n_wht,
    uint32_t batch_size,
    float post_mlp_scalar,
    int dense_ran,
    float* custom_out_dst = NULL
) {
    CgExtBatchAsyncState st;
    int brc = cg_ext_moe_batch_begin_d2h(m, lb, n_raw, batch_size, &st);
    if (brc <= 0) return brc;
    return cg_ext_moe_batch_finish_and_launch(
        m, layer_idx, lb, n_raw, n_wht, batch_size, post_mlp_scalar, dense_ran, &st, custom_out_dst);
}

static inline void cg_launch_moe_experts(
    CudaGraphModel* m,
    CudaLayerState* lb,
    const float* exp_in_f32,
    float* out_dst,
    int q8_ready,
    int allow_async_fill,
    int allow_w4_dp4a
) {
    if (m->capturing_graph && lb->moe_on_host) {
        /* D1 safety invariant: never capture host-offload MoE nodes inside CUDA Graph. */
        return;
    }

    PrismMetalModelConfig c = m->cfg;
    uint32_t h = c.hidden_size;
    uint32_t mi = c.moe_inter_dim;
    uint32_t tk = c.moe_top_k;
    uint32_t gs = c.group_size;
    uint32_t g_h_m = (h + gs - 1u) / gs;
    uint32_t g_m = (mi + gs - 1u) / gs;
    int exact_w4_pair = (lb->moe_gu_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 &&
                         lb->moe_dn_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128);
    int exact_w8_pair = (lb->moe_gu_spec.mode == PRISM_METAL_QUANT_W8 &&
                         lb->moe_dn_spec.mode == PRISM_METAL_QUANT_W8);

    int use_w4_dp4a_cache = (allow_w4_dp4a && exact_w4_pair && lb->moe_on_host && !lb->moe_external_tiered &&
                             lb->moe_cache_slots >= 4u &&
                             gs == 64u && (h & 255u) == 0u && (mi & 63u) == 0u &&
                             m->buf_xq && h <= m->buf_xq_cap && mi <= m->buf_xq_cap &&
                             m->buf_moe_slot_map && m->buf_moe_need_fill);
    int use_generic_cache = (!use_w4_dp4a_cache && lb->moe_on_host && !lb->moe_external_tiered &&
                             lb->moe_cache_slots >= 4u &&
                             m->buf_moe_slot_map && m->buf_moe_need_fill);
    int use_cache = (use_w4_dp4a_cache || use_generic_cache);

    /* Path A-Cached: Pageable host-memory MoE (W4, GGML, W8, FP8, NVFP4) with VRAM ExpertCachePool + HOST_STAGE fast-lane. */
    if (use_cache && lb->moe_host_is_pinned == 0u) {
        size_t gu_w_e = cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
        size_t gu_s_e = cg_spec_scale_bytes(lb->moe_gu_spec, 2u * mi, h, gs);
        size_t dn_w_e = cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
        size_t dn_s_e = cg_spec_scale_bytes(lb->moe_dn_spec, h, mi, gs);
        if (!m->h_moe_top_idx || !m->h_moe_slot_map || !m->h_moe_need_fill || !m->h_moe_exec_slot_map ||
            tk == 0u || tk > 16u || gu_w_e == 0u || dn_w_e == 0u) {
            goto pageable_uncached_fallback;
        }
        if (m->prefetch_done_event) {
            cudaStreamWaitEvent(m->stream, m->prefetch_done_event, 0);
        }
        ck_moe_cache_resolve<<<1, 32, 0, m->stream>>>(
            m->buf_moe_top_idx, lb->moe_cache_tags, lb->moe_cache_rr,
            m->buf_moe_slot_map, m->buf_moe_need_fill, m->d_moe_cache_stats, tk, lb->moe_cache_slots);
        if (use_w4_dp4a_cache && !q8_ready) {
            ck_quantize_q8_64<<<dim3(h >> 6, 1u), 32, 0, m->stream>>>(exp_in_f32, m->buf_xq, m->buf_xs, h);
            q8_ready = 1;
        }
        if (cudaMemcpyAsync(m->h_moe_top_idx, m->buf_moe_top_idx, (size_t)tk * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaMemcpyAsync(m->h_moe_slot_map, m->buf_moe_slot_map, (size_t)tk * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaMemcpyAsync(m->h_moe_need_fill, m->buf_moe_need_fill, (size_t)tk * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaStreamSynchronize(m->stream) != cudaSuccess) {
            return;
        }

        uint32_t ne = c.moe_num_experts;
        uint32_t save_tk = (tk <= 16u) ? tk : 16u;
        lb->moe_last_top_count = save_tk;
        uint32_t miss_count = 0u;
        int32_t orig_slots[16];
        for (uint32_t k = 0u; k < tk; ++k) {
            uint32_t eid = m->h_moe_top_idx[k];
            if (eid >= ne) eid = 0u;
            m->h_moe_top_idx[k] = eid;
            if (k < save_tk) lb->moe_last_top_idx[k] = eid;
            orig_slots[k] = m->h_moe_slot_map[k];
            m->h_moe_exec_slot_map[k] = m->h_moe_slot_map[k];
            if (m->h_moe_need_fill[k] != 0u || m->h_moe_slot_map[k] < 0) {
                miss_count++;
            }
        }

        const uint8_t* host_gu_w_ptr = m->moe_stage_gu_w;
        const __half* host_gu_s_ptr = (const __half*)m->moe_stage_gu_s;
        const uint8_t* host_dn_w_ptr = m->moe_stage_dn_w;
        const __half* host_dn_s_ptr = (const __half*)m->moe_stage_dn_s;
        cudaStream_t stage_stream = m->prefetch_stream ? m->prefetch_stream : m->copy_stream;
        if (!stage_stream) stage_stream = m->stream;

        uint32_t used_chunk = 0u;
        int using_host_stage_fast = 0;

        if (miss_count > 0u && miss_count <= 2u &&
            gu_w_e <= m->host_stage_gu_w_stride && dn_w_e <= m->host_stage_dn_w_stride &&
            gu_s_e <= m->host_stage_gu_s_stride && dn_s_e <= m->host_stage_dn_s_stride &&
            cg_host_stage_acquire_chunk(m, &used_chunk)) {
            /* 3-Way Fast-Lane 1: HOST_STAGE zero-copy pinned ring for 1-2 cold experts without blocking compute. */
            using_host_stage_fast = 1;
            size_t d_gu_w_base = (size_t)used_chunk * (2u * m->host_stage_gu_w_stride);
            size_t d_gu_s_base = (size_t)used_chunk * (2u * m->host_stage_gu_s_stride);
            size_t d_dn_w_base = (size_t)used_chunk * (2u * m->host_stage_dn_w_stride);
            size_t d_dn_s_base = (size_t)used_chunk * (2u * m->host_stage_dn_s_stride);
            host_gu_w_ptr = m->d_host_stage_gu_w + d_gu_w_base;
            host_gu_s_ptr = (const __half*)((const uint8_t*)m->d_host_stage_gu_s + d_gu_s_base);
            host_dn_w_ptr = m->d_host_stage_dn_w + d_dn_w_base;
            host_dn_s_ptr = (const __half*)((const uint8_t*)m->d_host_stage_dn_s + d_dn_s_base);

            uint32_t local_miss = 0u;
            int has_backfill = 0;
            for (uint32_t k = 0u; k < tk; ++k) {
                int32_t slot = orig_slots[k];
                if (m->h_moe_need_fill[k] == 0u && slot >= 0) continue;
                uint32_t eid = m->h_moe_top_idx[k];
                cg_host_stage_copy_into_chunk(m, lb, used_chunk, local_miss, eid, gu_w_e, gu_s_e, dn_w_e, dn_s_e);
                m->h_moe_exec_slot_map[k] = -(int32_t)(local_miss + 2u);
                if (slot >= 0) {
                    /* Backfill VRAM cache slot asynchronously from pinned HOST_STAGE while GPU SMs compute. */
                    has_backfill = 1;
                    (void)cudaMemcpyAsync(
                        lb->moe_cache_gu_w + (size_t)slot * gu_w_e,
                        m->h_host_stage_gu_w + d_gu_w_base + (size_t)local_miss * gu_w_e,
                        gu_w_e, cudaMemcpyHostToDevice, stage_stream);
                    (void)cudaMemcpyAsync(
                        lb->moe_cache_dn_w + (size_t)slot * dn_w_e,
                        m->h_host_stage_dn_w + d_dn_w_base + (size_t)local_miss * dn_w_e,
                        dn_w_e, cudaMemcpyHostToDevice, stage_stream);
                    if (gu_s_e > 0u && lb->moe_cache_gu_s && m->h_host_stage_gu_s) {
                        (void)cudaMemcpyAsync(
                            (uint8_t*)lb->moe_cache_gu_s + (size_t)slot * gu_s_e,
                            (const uint8_t*)m->h_host_stage_gu_s + d_gu_s_base + (size_t)local_miss * gu_s_e,
                            gu_s_e, cudaMemcpyHostToDevice, stage_stream);
                    }
                    if (dn_s_e > 0u && lb->moe_cache_dn_s && m->h_host_stage_dn_s) {
                        (void)cudaMemcpyAsync(
                            (uint8_t*)lb->moe_cache_dn_s + (size_t)slot * dn_s_e,
                            (const uint8_t*)m->h_host_stage_dn_s + d_dn_s_base + (size_t)local_miss * dn_s_e,
                            dn_s_e, cudaMemcpyHostToDevice, stage_stream);
                    }
                }
                local_miss++;
            }
            if (has_backfill) {
                if (m->host_stage_copy_events[used_chunk]) {
                    cudaEventRecord(m->host_stage_copy_events[used_chunk], stage_stream);
                }
                if (m->prefetch_done_event) {
                    cudaEventRecord(m->prefetch_done_event, stage_stream);
                }
            }
            (void)cudaMemcpyAsync(m->buf_moe_slot_map, m->h_moe_exec_slot_map, (size_t)tk * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, m->stream);
        } else if (miss_count > 0u) {
            /* Bulk misses (> 2) on pageable-staged layer: CE DMA fill missing VRAM cache slots + stage conflicts. */
            int patched = 0;
            for (uint32_t k = 0u; k < tk; ++k) {
                int32_t slot = orig_slots[k];
                if (m->h_moe_need_fill[k] == 0u && slot >= 0) continue;
                uint32_t eid = m->h_moe_top_idx[k];
                if (slot >= 0) {
                    (void)cudaMemcpyAsync(
                        lb->moe_cache_gu_w + (size_t)slot * gu_w_e,
                        (const uint8_t*)lb->moe_host_gu_w + (size_t)eid * gu_w_e,
                        gu_w_e, cudaMemcpyHostToDevice, stage_stream);
                    (void)cudaMemcpyAsync(
                        lb->moe_cache_dn_w + (size_t)slot * dn_w_e,
                        (const uint8_t*)lb->moe_host_dn_w + (size_t)eid * dn_w_e,
                        dn_w_e, cudaMemcpyHostToDevice, stage_stream);
                    if (gu_s_e > 0u && lb->moe_cache_gu_s && lb->moe_host_gu_s) {
                        (void)cudaMemcpyAsync(
                            (uint8_t*)lb->moe_cache_gu_s + (size_t)slot * gu_s_e,
                            (const uint8_t*)lb->moe_host_gu_s + (size_t)eid * gu_s_e,
                            gu_s_e, cudaMemcpyHostToDevice, stage_stream);
                    }
                    if (dn_s_e > 0u && lb->moe_cache_dn_s && lb->moe_host_dn_s) {
                        (void)cudaMemcpyAsync(
                            (uint8_t*)lb->moe_cache_dn_s + (size_t)slot * dn_s_e,
                            (const uint8_t*)lb->moe_host_dn_s + (size_t)eid * dn_s_e,
                            dn_s_e, cudaMemcpyHostToDevice, stage_stream);
                    }
                } else if (m->moe_stage_gu_w && m->moe_stage_dn_w &&
                           (size_t)tk * gu_w_e <= m->moe_stage_gu_w_cap &&
                           (size_t)tk * dn_w_e <= m->moe_stage_dn_w_cap) {
                    (void)cudaMemcpyAsync(
                        m->moe_stage_gu_w + (size_t)k * gu_w_e,
                        (const uint8_t*)lb->moe_host_gu_w + (size_t)eid * gu_w_e,
                        gu_w_e, cudaMemcpyHostToDevice, stage_stream);
                    (void)cudaMemcpyAsync(
                        m->moe_stage_dn_w + (size_t)k * dn_w_e,
                        (const uint8_t*)lb->moe_host_dn_w + (size_t)eid * dn_w_e,
                        dn_w_e, cudaMemcpyHostToDevice, stage_stream);
                    if (gu_s_e > 0u && m->moe_stage_gu_s && lb->moe_host_gu_s) {
                        (void)cudaMemcpyAsync(
                            (uint8_t*)m->moe_stage_gu_s + (size_t)k * gu_s_e,
                            (const uint8_t*)lb->moe_host_gu_s + (size_t)eid * gu_s_e,
                            gu_s_e, cudaMemcpyHostToDevice, stage_stream);
                    }
                    if (dn_s_e > 0u && m->moe_stage_dn_s && lb->moe_host_dn_s) {
                        (void)cudaMemcpyAsync(
                            (uint8_t*)m->moe_stage_dn_s + (size_t)k * dn_s_e,
                            (const uint8_t*)lb->moe_host_dn_s + (size_t)eid * dn_s_e,
                            dn_s_e, cudaMemcpyHostToDevice, stage_stream);
                    }
                    m->h_moe_exec_slot_map[k] = -(int32_t)(k + 2u);
                    patched = 1;
                }
            }
            if (patched) {
                (void)cudaMemcpyAsync(m->buf_moe_slot_map, m->h_moe_exec_slot_map, (size_t)tk * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, m->stream);
            }
            if (stage_stream != m->stream && m->prefetch_done_event) {
                cudaEventRecord(m->prefetch_done_event, stage_stream);
                cudaStreamWaitEvent(m->stream, m->prefetch_done_event, 0);
            }
        }

        if (use_w4_dp4a_cache) {
            ck_moe_gate_up_w4_cached_dp4a<<<dim3((mi + 3u) / 4u, tk), 64, 0, m->stream>>>(
                m->buf_xq, m->buf_xs,
                lb->moe_cache_gu_w, (const __half*)lb->moe_cache_gu_s, host_gu_w_ptr, host_gu_s_ptr,
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_act, mi, h, g_h_m, c.act_kind, c.swiglu_limit);
            if (cg_spec_uses_wht(lb->moe_dn_spec) && lb->moe_down_wht > 1u && (mi % lb->moe_down_wht) == 0u) {
                cg_launch_wht_inplace(m, m->buf_moe_act, tk * mi, lb->moe_down_wht);
            }
            ck_quantize_q8_64<<<dim3(mi >> 6, tk), 32, 0, m->stream>>>(m->buf_moe_act, m->buf_xq, m->buf_xs, mi);
            ck_moe_down_reduce_w4_cached_dp4a<<<(h + 7u) / 8u, 128, 0, m->stream>>>(
                m->buf_xq, m->buf_xs,
                lb->moe_cache_dn_w, (const __half*)lb->moe_cache_dn_s, host_dn_w_ptr, host_dn_s_ptr,
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_top_w, out_dst, h, mi, g_m, tk);
        } else if (lb->moe_gu_spec.mode == PRISM_METAL_QUANT_GGML &&
                   lb->moe_dn_spec.mode == PRISM_METAL_QUANT_GGML &&
                   (lb->moe_gate_bias || lb->moe_up_bias || lb->moe_down_bias || lb->moe_interleaved_gate_up) &&
                   m->d_ext_descs != NULL) {
            size_t gu_wb = cg_spec_row_bytes(lb->moe_gu_spec, h);
            size_t dn_wb = cg_spec_row_bytes(lb->moe_dn_spec, mi);
            ck_fill_cached_ggml_descs<<<1, 32, 0, m->stream>>>(
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->d_ext_descs,
                lb->moe_cache_gu_w, lb->moe_cache_dn_w, host_gu_w_ptr, host_dn_w_ptr,
                lb->moe_gate_bias, lb->moe_up_bias, lb->moe_down_bias,
                lb->moe_gu_spec.ggml_kind, lb->moe_dn_spec.ggml_kind,
                lb->moe_interleaved_gate_up, gu_wb, dn_wb, mi, h, tk);
            ck_moe_ggml_ext_gate_up<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
                exp_in_f32, m->d_ext_descs, m->buf_moe_act, mi, h, c.act_kind, c.swiglu_limit);
            ck_moe_ggml_ext_down_reduce<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
                m->buf_moe_act, m->d_ext_descs, m->buf_moe_top_w, out_dst, h, mi, tk);
        } else {
            size_t gu_wb = cg_spec_row_bytes(lb->moe_gu_spec, h);
            size_t gu_sb = (size_t)g_h_m * cg_spec_scale_elem_size(lb->moe_gu_spec);
            size_t dn_wb = cg_spec_row_bytes(lb->moe_dn_spec, mi);
            size_t dn_sb = (size_t)g_m * cg_spec_scale_elem_size(lb->moe_dn_spec);
            ck_moe_gate_up_quant_cached<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
                exp_in_f32, lb->moe_cache_gu_w, lb->moe_cache_gu_s, host_gu_w_ptr, (const void*)host_gu_s_ptr,
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_act,
                mi, h, gs, gu_wb, gu_sb, lb->moe_gu_spec.mode, lb->moe_gu_spec.ggml_kind, c.act_kind, c.swiglu_limit);
            if (cg_spec_uses_wht(lb->moe_dn_spec) && lb->moe_down_wht > 1u && (mi % lb->moe_down_wht) == 0u) {
                cg_launch_wht_inplace(m, m->buf_moe_act, tk * mi, lb->moe_down_wht);
            }
            ck_moe_down_reduce_quant_cached<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
                m->buf_moe_act, lb->moe_cache_dn_w, lb->moe_cache_dn_s, host_dn_w_ptr, (const void*)host_dn_s_ptr,
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_top_w, out_dst,
                h, mi, gs, dn_wb, dn_sb, lb->moe_dn_spec.mode, lb->moe_dn_spec.ggml_kind, tk);
        }
        if (using_host_stage_fast && m->host_stage_events[used_chunk]) {
            cudaEventRecord(m->host_stage_events[used_chunk], m->stream);
        }
        return;
    }

pageable_uncached_fallback:
    /* Path A: Uncached pageable host-memory MoE via HOST_STAGE (tk<=2) or bounded VRAM staging arena. */
    if (lb->moe_on_host != 0u && lb->moe_host_is_pinned == 0u) {
        size_t gu_w_e = cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
        size_t gu_s_e = cg_spec_scale_bytes(lb->moe_gu_spec, 2u * mi, h, gs);
        size_t dn_w_e = cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
        size_t dn_s_e = cg_spec_scale_bytes(lb->moe_dn_spec, h, mi, gs);
        if (!m->h_moe_top_idx || !m->buf_moe_stage_idx || !m->moe_stage_gu_w || !m->moe_stage_dn_w ||
            tk == 0u || (size_t)tk * gu_w_e > m->moe_stage_gu_w_cap ||
            (size_t)tk * dn_w_e > m->moe_stage_dn_w_cap ||
            (gu_s_e > 0u && (!m->moe_stage_gu_s || (size_t)tk * gu_s_e > m->moe_stage_gu_s_cap)) ||
            (dn_s_e > 0u && (!m->moe_stage_dn_s || (size_t)tk * dn_s_e > m->moe_stage_dn_s_cap))) {
            return;
        }
        if (m->prefetch_done_event) {
            cudaStreamWaitEvent(m->stream, m->prefetch_done_event, 0);
        }
        if (cudaMemcpyAsync(m->h_moe_top_idx, m->buf_moe_top_idx, (size_t)tk * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, m->stream) != cudaSuccess ||
            cudaStreamSynchronize(m->stream) != cudaSuccess) {
            return;
        }
        uint32_t ne = c.moe_num_experts;
        uint32_t save_tk = (tk <= 16u) ? tk : 16u;
        lb->moe_last_top_count = save_tk;
        const uint8_t* exec_gu_w = m->moe_stage_gu_w;
        void* exec_gu_s = m->moe_stage_gu_s;
        const uint8_t* exec_dn_w = m->moe_stage_dn_w;
        void* exec_dn_s = m->moe_stage_dn_s;
        uint32_t used_chunk = 0u;
        int using_host_stage = 0;

        if (tk <= 2u && gu_w_e <= m->host_stage_gu_w_stride && dn_w_e <= m->host_stage_dn_w_stride &&
            gu_s_e <= m->host_stage_gu_s_stride && dn_s_e <= m->host_stage_dn_s_stride &&
            cg_host_stage_acquire_chunk(m, &used_chunk)) {
            using_host_stage = 1;
            for (uint32_t k = 0u; k < tk; ++k) {
                uint32_t eid = m->h_moe_top_idx[k];
                if (eid >= ne) eid = 0u;
                if (k < save_tk) lb->moe_last_top_idx[k] = eid;
                cg_host_stage_copy_into_chunk(m, lb, used_chunk, k, eid, gu_w_e, gu_s_e, dn_w_e, dn_s_e);
            }
            exec_gu_w = m->d_host_stage_gu_w + (size_t)used_chunk * (2u * m->host_stage_gu_w_stride);
            exec_gu_s = (uint8_t*)m->d_host_stage_gu_s + (size_t)used_chunk * (2u * m->host_stage_gu_s_stride);
            exec_dn_w = m->d_host_stage_dn_w + (size_t)used_chunk * (2u * m->host_stage_dn_w_stride);
            exec_dn_s = (uint8_t*)m->d_host_stage_dn_s + (size_t)used_chunk * (2u * m->host_stage_dn_s_stride);
        } else {
            cudaStream_t stage_stream = m->prefetch_stream ? m->prefetch_stream : m->stream;
            for (uint32_t k = 0u; k < tk; ++k) {
                uint32_t eid = m->h_moe_top_idx[k];
                if (eid >= ne) eid = 0u;
                if (k < save_tk) lb->moe_last_top_idx[k] = eid;
                (void)cudaMemcpyAsync(
                    m->moe_stage_gu_w + (size_t)k * gu_w_e,
                    (const uint8_t*)lb->moe_host_gu_w + (size_t)eid * gu_w_e,
                    gu_w_e, cudaMemcpyHostToDevice, stage_stream);
                (void)cudaMemcpyAsync(
                    m->moe_stage_dn_w + (size_t)k * dn_w_e,
                    (const uint8_t*)lb->moe_host_dn_w + (size_t)eid * dn_w_e,
                    dn_w_e, cudaMemcpyHostToDevice, stage_stream);
                if (gu_s_e > 0u && m->moe_stage_gu_s && lb->moe_host_gu_s) {
                    (void)cudaMemcpyAsync(
                        (uint8_t*)m->moe_stage_gu_s + (size_t)k * gu_s_e,
                        (const uint8_t*)lb->moe_host_gu_s + (size_t)eid * gu_s_e,
                        gu_s_e, cudaMemcpyHostToDevice, stage_stream);
                }
                if (dn_s_e > 0u && m->moe_stage_dn_s && lb->moe_host_dn_s) {
                    (void)cudaMemcpyAsync(
                        (uint8_t*)m->moe_stage_dn_s + (size_t)k * dn_s_e,
                        (const uint8_t*)lb->moe_host_dn_s + (size_t)eid * dn_s_e,
                        dn_s_e, cudaMemcpyHostToDevice, stage_stream);
                }
            }
            if (m->prefetch_stream && m->prefetch_done_event) {
                cudaEventRecord(m->prefetch_done_event, m->prefetch_stream);
            }
        }
        int staged_q8_in = (allow_w4_dp4a && exact_w4_pair && gs == 64u && (h & 255u) == 0u &&
                            m->buf_xq && h <= m->buf_xq_cap) ? 1 : 0;
        if (staged_q8_in && !q8_ready) {
            ck_quantize_q8_64<<<dim3(h >> 6, 1u), 32, 0, m->stream>>>(exp_in_f32, m->buf_xq, m->buf_xs, h);
            q8_ready = 1;
        }
        if (!using_host_stage && m->prefetch_stream && m->prefetch_done_event) {
            cudaStreamWaitEvent(m->stream, m->prefetch_done_event, 0);
        }
        const uint32_t* stage_idx = m->buf_moe_stage_idx;
        if (staged_q8_in) {
            ck_moe_gate_up_w4_dp4a<<<dim3((mi + 3u) / 4u, tk), 64, 0, m->stream>>>(
                m->buf_xq, m->buf_xs, exec_gu_w, (const __half*)exec_gu_s,
                stage_idx, m->buf_moe_act, mi, h, g_h_m, c.act_kind, c.swiglu_limit);
        } else if (exact_w4_pair) {
            ck_moe_gate_up_w4<<<dim3((mi + 3u) / 4u, tk), 64, 0, m->stream>>>(
                exp_in_f32, exec_gu_w, (const __half*)exec_gu_s, stage_idx, m->buf_moe_act,
                mi, h, gs, g_h_m, c.act_kind, c.swiglu_limit);
        } else if (exact_w8_pair) {
            ck_moe_gate_up_w8<<<dim3((mi + 3u) / 4u, tk), 64, 0, m->stream>>>(
                exp_in_f32, (const int8_t*)exec_gu_w, (const __half*)exec_gu_s, stage_idx, m->buf_moe_act,
                mi, h, gs, g_h_m, c.act_kind, c.swiglu_limit);
        } else {
            if (m->h_ext_descs && m->d_ext_descs && m->h_moe_top_idx &&
                lb->moe_gu_spec.mode == PRISM_METAL_QUANT_GGML &&
                lb->moe_dn_spec.mode == PRISM_METAL_QUANT_GGML &&
                (lb->moe_gate_bias || lb->moe_up_bias || lb->moe_down_bias || lb->moe_interleaved_gate_up)) {
                size_t gu_wb = cg_spec_row_bytes(lb->moe_gu_spec, h);
                size_t dn_wb = cg_spec_row_bytes(lb->moe_dn_spec, mi);
                for (uint32_t k = 0u; k < tk; ++k) {
                    uint32_t eid = m->h_moe_top_idx[k];
                    CgExtExpertExecDesc d;
                    d.gate_w = exec_gu_w + (size_t)k * (size_t)(2u * mi) * gu_wb;
                    d.up_w = d.gate_w;
                    d.down_w = exec_dn_w + (size_t)k * (size_t)h * dn_wb;
                    d.gate_bias = lb->moe_gate_bias ? (lb->moe_gate_bias + (size_t)eid * mi) : NULL;
                    d.up_bias = lb->moe_up_bias ? (lb->moe_up_bias + (size_t)eid * mi) : NULL;
                    d.down_bias = lb->moe_down_bias ? (lb->moe_down_bias + (size_t)eid * h) : NULL;
                    d.gate_ggml_kind = lb->moe_gu_spec.ggml_kind;
                    d.up_ggml_kind = lb->moe_gu_spec.ggml_kind;
                    d.down_ggml_kind = lb->moe_dn_spec.ggml_kind;
                    d.split_gate_up = 0u;
                    d.interleaved_gate_up = lb->moe_interleaved_gate_up;
                    d.gate_row_bytes = gu_wb;
                    d.up_row_bytes = gu_wb;
                    d.down_row_bytes = dn_wb;
                    m->h_ext_descs[k] = d;
                }
                (void)cudaMemcpyAsync(m->d_ext_descs, m->h_ext_descs, (size_t)tk * sizeof(CgExtExpertExecDesc),
                                      cudaMemcpyHostToDevice, m->stream);
                ck_moe_ggml_ext_gate_up<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
                    exp_in_f32, m->d_ext_descs, m->buf_moe_act, mi, h, c.act_kind, c.swiglu_limit);
                ck_moe_ggml_ext_down_reduce<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
                    m->buf_moe_act, m->d_ext_descs, m->buf_moe_top_w, out_dst, h, mi, tk);
                if (using_host_stage && m->host_stage_events[used_chunk]) {
                    cudaEventRecord(m->host_stage_events[used_chunk], m->stream);
                }
                return;
            }
            size_t gu_wb = cg_spec_row_bytes(lb->moe_gu_spec, h);
            size_t gu_sb = (size_t)g_h_m * cg_spec_scale_elem_size(lb->moe_gu_spec);
            ck_moe_gate_up_quant<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
                exp_in_f32, exec_gu_w, exec_gu_s, stage_idx, m->buf_moe_act,
                mi, h, gs, gu_wb, gu_sb, lb->moe_gu_spec.mode, lb->moe_gu_spec.ggml_kind, c.act_kind, c.swiglu_limit);
        }
        if (cg_spec_uses_wht(lb->moe_dn_spec) && lb->moe_down_wht > 1u && (mi % lb->moe_down_wht) == 0u) {
            cg_launch_wht_inplace(m, m->buf_moe_act, tk * mi, lb->moe_down_wht);
        }
        if (allow_w4_dp4a && exact_w4_pair && gs == 64u && (mi & 63u) == 0u &&
            m->buf_xq && mi <= m->buf_xq_cap && tk <= CUDA_GRAPH_PREFILL_CHUNK) {
            ck_quantize_q8_64<<<dim3(mi >> 6, tk), 32, 0, m->stream>>>(m->buf_moe_act, m->buf_xq, m->buf_xs, mi);
            ck_moe_down_reduce_w4_dp4a<<<(h + 7u) / 8u, 128, 0, m->stream>>>(
                m->buf_xq, m->buf_xs, exec_dn_w, (const __half*)exec_dn_s,
                stage_idx, m->buf_moe_top_w, out_dst, h, mi, g_m, tk);
        } else if (exact_w4_pair) {
            ck_moe_down_reduce_w4<<<(h + 7u) / 8u, 128, 0, m->stream>>>(
                m->buf_moe_act, exec_dn_w, (const __half*)exec_dn_s,
                stage_idx, m->buf_moe_top_w, out_dst, h, mi, gs, g_m, tk);
        } else if (exact_w8_pair) {
            ck_moe_down_reduce_w8<<<(h + 7u) / 8u, 128, 0, m->stream>>>(
                m->buf_moe_act, (const int8_t*)exec_dn_w, (const __half*)exec_dn_s,
                stage_idx, m->buf_moe_top_w, out_dst, h, mi, gs, g_m, tk);
        } else {
            size_t dn_wb = cg_spec_row_bytes(lb->moe_dn_spec, mi);
            size_t dn_sb = (size_t)g_m * cg_spec_scale_elem_size(lb->moe_dn_spec);
            ck_moe_down_reduce_quant<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
                m->buf_moe_act, exec_dn_w, exec_dn_s, stage_idx, m->buf_moe_top_w, out_dst,
                h, mi, gs, dn_wb, dn_sb, lb->moe_dn_spec.mode, lb->moe_dn_spec.ggml_kind, tk);
        }
        if (using_host_stage && m->host_stage_events[used_chunk]) {
            cudaEventRecord(m->host_stage_events[used_chunk], m->stream);
        }
        return;
    }

    if (use_cache) {
        size_t gu_w_e = cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
        size_t gu_s_e = cg_spec_scale_bytes(lb->moe_gu_spec, 2u * mi, h, gs);
        size_t dn_w_e = cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
        size_t dn_s_e = cg_spec_scale_bytes(lb->moe_dn_spec, h, mi, gs);
        if (!m->capturing_graph && m->prefetch_done_event) {
            cudaStreamWaitEvent(m->stream, m->prefetch_done_event, 0);
        }
        ck_moe_cache_resolve<<<1, 32, 0, m->stream>>>(
            m->buf_moe_top_idx, lb->moe_cache_tags, lb->moe_cache_rr,
            m->buf_moe_slot_map, m->buf_moe_need_fill, m->d_moe_cache_stats, tk, lb->moe_cache_slots);
        cudaStream_t async_stream = m->prefetch_stream ? m->prefetch_stream : m->copy_stream;
        cudaEvent_t done_ev = m->prefetch_done_event ? m->prefetch_done_event : m->copy_done_event;
        if (allow_async_fill && !m->capturing_graph && async_stream && m->router_ready_event && done_ev) {
            cudaEventRecord(m->router_ready_event, m->stream);
            cudaStreamWaitEvent(async_stream, m->router_ready_event, 0);
            ck_moe_cache_fill_bytes<<<dim3(64, tk), 256, 0, async_stream>>>(
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_need_fill,
                lb->moe_gate_up_w, (const uint8_t*)lb->moe_gate_up_s, lb->moe_down_w, (const uint8_t*)lb->moe_down_s,
                lb->moe_cache_gu_w, (uint8_t*)lb->moe_cache_gu_s, lb->moe_cache_dn_w, (uint8_t*)lb->moe_cache_dn_s,
                gu_w_e, gu_s_e, dn_w_e, dn_s_e);
            cudaEventRecord(done_ev, async_stream);
            if (use_w4_dp4a_cache && !q8_ready) {
                ck_quantize_q8_64<<<dim3(h >> 6, 1u), 32, 0, m->stream>>>(exp_in_f32, m->buf_xq, m->buf_xs, h);
            }
            cudaStreamWaitEvent(m->stream, done_ev, 0);
        } else {
            ck_moe_cache_fill_bytes<<<dim3(64, tk), 256, 0, m->stream>>>(
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_need_fill,
                lb->moe_gate_up_w, (const uint8_t*)lb->moe_gate_up_s, lb->moe_down_w, (const uint8_t*)lb->moe_down_s,
                lb->moe_cache_gu_w, (uint8_t*)lb->moe_cache_gu_s, lb->moe_cache_dn_w, (uint8_t*)lb->moe_cache_dn_s,
                gu_w_e, gu_s_e, dn_w_e, dn_s_e);
            if (use_w4_dp4a_cache && !q8_ready) {
                ck_quantize_q8_64<<<dim3(h >> 6, 1u), 32, 0, m->stream>>>(exp_in_f32, m->buf_xq, m->buf_xs, h);
            }
        }
        if (use_w4_dp4a_cache) {
            ck_moe_gate_up_w4_cached_dp4a<<<dim3((mi + 3u) / 4u, tk), 64, 0, m->stream>>>(
                m->buf_xq, m->buf_xs,
                lb->moe_cache_gu_w, (const __half*)lb->moe_cache_gu_s, lb->moe_gate_up_w, (const __half*)lb->moe_gate_up_s,
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_act, mi, h, g_h_m, c.act_kind, c.swiglu_limit);
            if (cg_spec_uses_wht(lb->moe_dn_spec) && lb->moe_down_wht > 1u && (mi % lb->moe_down_wht) == 0u) {
                cg_launch_wht_inplace(m, m->buf_moe_act, tk * mi, lb->moe_down_wht);
            }
            ck_quantize_q8_64<<<dim3(mi >> 6, tk), 32, 0, m->stream>>>(m->buf_moe_act, m->buf_xq, m->buf_xs, mi);
            ck_moe_down_reduce_w4_cached_dp4a<<<(h + 7u) / 8u, 128, 0, m->stream>>>(
                m->buf_xq, m->buf_xs,
                lb->moe_cache_dn_w, (const __half*)lb->moe_cache_dn_s, lb->moe_down_w, (const __half*)lb->moe_down_s,
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_top_w, out_dst, h, mi, g_m, tk);
        } else if (lb->moe_gu_spec.mode == PRISM_METAL_QUANT_GGML &&
                   lb->moe_dn_spec.mode == PRISM_METAL_QUANT_GGML &&
                   (lb->moe_gate_bias || lb->moe_up_bias || lb->moe_down_bias || lb->moe_interleaved_gate_up) &&
                   m->d_ext_descs != NULL) {
            size_t gu_wb = cg_spec_row_bytes(lb->moe_gu_spec, h);
            size_t dn_wb = cg_spec_row_bytes(lb->moe_dn_spec, mi);
            ck_fill_cached_ggml_descs<<<1, 32, 0, m->stream>>>(
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->d_ext_descs,
                lb->moe_cache_gu_w, lb->moe_cache_dn_w, lb->moe_gate_up_w, lb->moe_down_w,
                lb->moe_gate_bias, lb->moe_up_bias, lb->moe_down_bias,
                lb->moe_gu_spec.ggml_kind, lb->moe_dn_spec.ggml_kind,
                lb->moe_interleaved_gate_up, gu_wb, dn_wb, mi, h, tk);
            ck_moe_ggml_ext_gate_up<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
                exp_in_f32, m->d_ext_descs, m->buf_moe_act, mi, h, c.act_kind, c.swiglu_limit);
            ck_moe_ggml_ext_down_reduce<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
                m->buf_moe_act, m->d_ext_descs, m->buf_moe_top_w, out_dst, h, mi, tk);
        } else {
            size_t gu_wb = cg_spec_row_bytes(lb->moe_gu_spec, h);
            size_t gu_sb = (size_t)g_h_m * cg_spec_scale_elem_size(lb->moe_gu_spec);
            size_t dn_wb = cg_spec_row_bytes(lb->moe_dn_spec, mi);
            size_t dn_sb = (size_t)g_m * cg_spec_scale_elem_size(lb->moe_dn_spec);
            ck_moe_gate_up_quant_cached<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
                exp_in_f32, lb->moe_cache_gu_w, lb->moe_cache_gu_s, lb->moe_gate_up_w, lb->moe_gate_up_s,
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_act,
                mi, h, gs, gu_wb, gu_sb, lb->moe_gu_spec.mode, lb->moe_gu_spec.ggml_kind, c.act_kind, c.swiglu_limit);
            if (cg_spec_uses_wht(lb->moe_dn_spec) && lb->moe_down_wht > 1u && (mi % lb->moe_down_wht) == 0u) {
                cg_launch_wht_inplace(m, m->buf_moe_act, tk * mi, lb->moe_down_wht);
            }
            ck_moe_down_reduce_quant_cached<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
                m->buf_moe_act, lb->moe_cache_dn_w, lb->moe_cache_dn_s, lb->moe_down_w, lb->moe_down_s,
                m->buf_moe_top_idx, m->buf_moe_slot_map, m->buf_moe_top_w, out_dst,
                h, mi, gs, dn_wb, dn_sb, lb->moe_dn_spec.mode, lb->moe_dn_spec.ggml_kind, tk);
        }
        return;
    }

    if (allow_w4_dp4a && exact_w4_pair && !lb->moe_on_host && gs == 64u && (h & 255u) == 0u &&
        m->buf_xq && h <= m->buf_xq_cap) {
        if (!q8_ready) ck_quantize_q8_64<<<dim3(h >> 6, 1u), 32, 0, m->stream>>>(exp_in_f32, m->buf_xq, m->buf_xs, h);
        ck_moe_gate_up_w4_dp4a<<<dim3((mi + 3u) / 4u, tk), 64, 0, m->stream>>>(
            m->buf_xq, m->buf_xs, lb->moe_gate_up_w, (const __half*)lb->moe_gate_up_s,
            m->buf_moe_top_idx, m->buf_moe_act, mi, h, g_h_m, c.act_kind, c.swiglu_limit);
    } else if (exact_w4_pair) {
        ck_moe_gate_up_w4<<<dim3((mi + 3u) / 4u, tk), 64, 0, m->stream>>>(
            exp_in_f32, lb->moe_gate_up_w, (const __half*)lb->moe_gate_up_s, m->buf_moe_top_idx, m->buf_moe_act,
            mi, h, gs, g_h_m, c.act_kind, c.swiglu_limit);
    } else if (exact_w8_pair) {
        ck_moe_gate_up_w8<<<dim3((mi + 3u) / 4u, tk), 64, 0, m->stream>>>(
            exp_in_f32, (const int8_t*)lb->moe_gate_up_w, (const __half*)lb->moe_gate_up_s, m->buf_moe_top_idx, m->buf_moe_act,
            mi, h, gs, g_h_m, c.act_kind, c.swiglu_limit);
    } else {
        if ((!lb->moe_on_host || lb->moe_host_is_pinned) && lb->moe_gu_spec.mode == PRISM_METAL_QUANT_GGML &&
            lb->moe_dn_spec.mode == PRISM_METAL_QUANT_GGML &&
            (lb->moe_gate_bias || lb->moe_up_bias || lb->moe_down_bias || lb->moe_interleaved_gate_up) &&
            m->d_ext_descs != NULL) {
            size_t gu_wb = cg_spec_row_bytes(lb->moe_gu_spec, h);
            size_t dn_wb = cg_spec_row_bytes(lb->moe_dn_spec, mi);
            ck_fill_resident_ggml_descs<<<1, 32, 0, m->stream>>>(
                m->buf_moe_top_idx, m->d_ext_descs, lb->moe_gate_up_w, lb->moe_down_w,
                lb->moe_gate_bias, lb->moe_up_bias, lb->moe_down_bias,
                lb->moe_gu_spec.ggml_kind, lb->moe_dn_spec.ggml_kind,
                lb->moe_interleaved_gate_up, gu_wb, dn_wb, mi, h, tk);
            ck_moe_ggml_ext_gate_up<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
                exp_in_f32, m->d_ext_descs, m->buf_moe_act, mi, h, c.act_kind, c.swiglu_limit);
            ck_moe_ggml_ext_down_reduce<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
                m->buf_moe_act, m->d_ext_descs, m->buf_moe_top_w, out_dst, h, mi, tk);
            return;
        }
        size_t gu_wb = cg_spec_row_bytes(lb->moe_gu_spec, h);
        size_t gu_sb = (size_t)g_h_m * cg_spec_scale_elem_size(lb->moe_gu_spec);
        ck_moe_gate_up_quant<<<dim3((mi + 3u) / 4u, tk), 128, 0, m->stream>>>(
            exp_in_f32, lb->moe_gate_up_w, lb->moe_gate_up_s, m->buf_moe_top_idx, m->buf_moe_act,
            mi, h, gs, gu_wb, gu_sb, lb->moe_gu_spec.mode, lb->moe_gu_spec.ggml_kind, c.act_kind, c.swiglu_limit);
    }

    if (cg_spec_uses_wht(lb->moe_dn_spec) && lb->moe_down_wht > 1u && (mi % lb->moe_down_wht) == 0u) {
        cg_launch_wht_inplace(m, m->buf_moe_act, tk * mi, lb->moe_down_wht);
    }

    if (allow_w4_dp4a && exact_w4_pair && gs == 64u && (mi & 63u) == 0u &&
        m->buf_xq && mi <= m->buf_xq_cap && tk <= CUDA_GRAPH_PREFILL_CHUNK) {
        ck_quantize_q8_64<<<dim3(mi >> 6, tk), 32, 0, m->stream>>>(m->buf_moe_act, m->buf_xq, m->buf_xs, mi);
        ck_moe_down_reduce_w4_dp4a<<<(h + 7u) / 8u, 128, 0, m->stream>>>(
            m->buf_xq, m->buf_xs, lb->moe_down_w, (const __half*)lb->moe_down_s,
            m->buf_moe_top_idx, m->buf_moe_top_w, out_dst, h, mi, g_m, tk);
    } else if (exact_w4_pair) {
        ck_moe_down_reduce_w4<<<(h + 7u) / 8u, 128, 0, m->stream>>>(
            m->buf_moe_act, lb->moe_down_w, (const __half*)lb->moe_down_s,
            m->buf_moe_top_idx, m->buf_moe_top_w, out_dst, h, mi, gs, g_m, tk);
    } else if (exact_w8_pair) {
        ck_moe_down_reduce_w8<<<(h + 7u) / 8u, 128, 0, m->stream>>>(
            m->buf_moe_act, (const int8_t*)lb->moe_down_w, (const __half*)lb->moe_down_s,
            m->buf_moe_top_idx, m->buf_moe_top_w, out_dst, h, mi, gs, g_m, tk);
    } else {
        size_t dn_wb = cg_spec_row_bytes(lb->moe_dn_spec, mi);
        size_t dn_sb = (size_t)g_m * cg_spec_scale_elem_size(lb->moe_dn_spec);
        ck_moe_down_reduce_quant<<<(h + 3u) / 4u, 128, 0, m->stream>>>(
            m->buf_moe_act, lb->moe_down_w, lb->moe_down_s, m->buf_moe_top_idx, m->buf_moe_top_w, out_dst,
            h, mi, gs, dn_wb, dn_sb, lb->moe_dn_spec.mode, lb->moe_dn_spec.ggml_kind, tk);
    }
}

/* Asynchronous L-1 -> L lookahead prefetch handoff on prefetch_stream (non-blocking). */
static inline void cg_lookahead_handoff_to_layer(CudaGraphModel* m, uint32_t l) {
    if (!m || m->capturing_graph || l >= m->cfg.num_layers) return;
    CudaLayerState* lb = &m->layers[l];
    if (!lb->moe_on_host || !m->prefetch_stream || !m->lookahead_ready_event || !m->prefetch_done_event) {
        return;
    }
    cudaEventRecord(m->lookahead_ready_event, m->stream);
    cudaStreamWaitEvent(m->prefetch_stream, m->lookahead_ready_event, 0);

    if (lb->moe_host_is_pinned && !lb->moe_external_tiered && lb->moe_cache_slots >= 4u && lb->moe_last_top_count > 0u &&
        m->buf_moe_lookahead_idx && m->buf_moe_lookahead_slot_map && m->buf_moe_lookahead_need_fill) {
        uint32_t tk = lb->moe_last_top_count;
        uint32_t h = m->cfg.hidden_size;
        uint32_t mi = m->cfg.moe_inter_dim;
        uint32_t gs = m->cfg.group_size;
        size_t gu_w_e = cg_spec_weight_bytes(lb->moe_gu_spec, 2u * mi, h);
        size_t gu_s_e = cg_spec_scale_bytes(lb->moe_gu_spec, 2u * mi, h, gs);
        size_t dn_w_e = cg_spec_weight_bytes(lb->moe_dn_spec, h, mi);
        size_t dn_s_e = cg_spec_scale_bytes(lb->moe_dn_spec, h, mi, gs);
        if (gu_w_e > 0u && dn_w_e > 0u &&
            cudaMemcpyAsync(m->buf_moe_lookahead_idx, lb->moe_last_top_idx,
                            (size_t)tk * sizeof(uint32_t), cudaMemcpyHostToDevice, m->prefetch_stream) == cudaSuccess) {
            ck_moe_cache_resolve<<<1, 32, 0, m->prefetch_stream>>>(
                m->buf_moe_lookahead_idx, lb->moe_cache_tags, lb->moe_cache_rr,
                m->buf_moe_lookahead_slot_map, m->buf_moe_lookahead_need_fill, NULL, tk, lb->moe_cache_slots);
            ck_moe_cache_fill_bytes<<<dim3(64, tk), 256, 0, m->prefetch_stream>>>(
                m->buf_moe_lookahead_idx, m->buf_moe_lookahead_slot_map, m->buf_moe_lookahead_need_fill,
                lb->moe_gate_up_w, (const uint8_t*)lb->moe_gate_up_s, lb->moe_down_w, (const uint8_t*)lb->moe_down_s,
                lb->moe_cache_gu_w, (uint8_t*)lb->moe_cache_gu_s, lb->moe_cache_dn_w, (uint8_t*)lb->moe_cache_dn_s,
                gu_w_e, gu_s_e, dn_w_e, dn_s_e);
        }
    }
    cudaEventRecord(m->prefetch_done_event, m->prefetch_stream);
}

#endif /* PRISM_HAL_CUDA_GRAPH_DISPATCH_CUH */
