#ifndef PRISM_HAL_METAL_RUNTIME_EXT_H
#define PRISM_HAL_METAL_RUNTIME_EXT_H

#import "metal_common.h"
#import "metal_quant_desc.h"
#import "metal_repack.h"

static inline void layer_in_norm_flags(
    PrismMetalLayerBuffers* lb,
    int* out_need_raw,
    int* out_need_wht
) {
    int need_raw = 0, need_wht = 0;
    if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
        int is_kv_shared = (lb.kvSourceLayer >= 0);
        int qw = prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_Q]);
        need_wht |= qw;
        need_raw |= !qw;
        if (!is_kv_shared) {
            int kw = prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_K]);
            int vw = prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_V]);
            need_wht |= (kw || vw);
            need_raw |= (!kw || !vw);
        }
        if (lb.hasQsa) {
            int qsa_qw = prism_quant_spec_uses_wht(lb.qsaQSpec);
            int qsa_kw = prism_quant_spec_uses_wht(lb.qsaKSpec);
            need_wht |= (qsa_qw || qsa_kw);
            need_raw |= (!qsa_qw || !qsa_kw);
            if (lb.qsaHasWeightsProj) {
                int qsa_ww = prism_quant_spec_uses_wht(lb.qsaWeightsSpec);
                need_wht |= qsa_ww;
                need_raw |= !qsa_ww;
            }
        }
    } else {
        for (uint32_t s = SLOT_GDN_QKV; s <= SLOT_GDN_B; ++s) {
            int w = prism_quant_spec_uses_wht(lb.slotQuants.slots[s]);
            need_wht |= w;
            need_raw |= !w;
        }
    }
    *out_need_raw = need_raw;
    *out_need_wht = need_wht;
}

static inline void encode_copy_wht_batch(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src_buf,
    id<MTLBuffer> dst_buf,
    uint32_t dim,
    uint32_t batch_size,
    uint32_t max_wht
) {
    uint32_t blk = adaptive_wht_block(dim, max_wht);
    uint32_t total_n = batch_size * dim;
    [enc setComputePipelineState:g_p_copy_wht];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:0 atIndex:1];
    [enc setBytes:&total_n length:sizeof(total_n) atIndex:2];
    [enc setBytes:&blk length:sizeof(blk) atIndex:3];
    if (blk > 1u && (total_n % blk) == 0u) {
        uint32_t tg = (blk == 128u) ? 32u : ((blk >= 64u) ? 64u : 32u);
        [enc dispatchThreadgroups:MTLSizeMake(total_n / blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((total_n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static inline void prepare_norm_dual(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> norm_w,
    uint32_t n,
    float eps,
    uint32_t max_wht,
    uint32_t batch_size,
    int need_raw,
    int need_wht,
    id<MTLBuffer> __strong * out_raw,
    id<MTLBuffer> __strong * out_wht
) {
    uint32_t eff_wht = adaptive_wht_block(n, max_wht);
    if (need_raw && need_wht && eff_wht > 1u && m.bufNormWht) {
        if (g_p_rmsnorm_dual != nil) {
            C_NormParams np = { n, eps, eff_wht, 0u };
            [enc setComputePipelineState:g_p_rmsnorm_dual];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:norm_w offset:0 atIndex:1];
            [enc setBuffer:m.bufNorm offset:0 atIndex:2];
            [enc setBuffer:m.bufNormWht offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            *out_raw = m.bufNorm;
            *out_wht = m.bufNormWht;
            return;
        }
        C_NormParams np = { n, eps, 1u, 0u };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:norm_w offset:0 atIndex:1];
        [enc setBuffer:m.bufNorm offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_copy_wht_batch(enc, m.bufNorm, m.bufNormWht, n, batch_size, eff_wht);
        *out_raw = m.bufNorm;
        *out_wht = m.bufNormWht;
        return;
    }
    int run_wht_directly = need_wht && !need_raw;
    C_NormParams np = { n, eps, run_wht_directly ? eff_wht : 1u, 0u };
    [enc setComputePipelineState:g_p_rmsnorm];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:norm_w offset:0 atIndex:1];
    [enc setBuffer:m.bufNorm offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    *out_raw = m.bufNorm;
    *out_wht = m.bufNorm;
}

static inline int encode_rmsnorm_add_and_next_norm_dual(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> in_buf,
    id<MTLBuffer> post_w,
    id<MTLBuffer> res_buf,
    id<MTLBuffer> next_w,
    uint32_t n,
    float eps,
    float layer_scalar,
    uint32_t has_post_norm,
    uint32_t max_wht,
    uint32_t batch_size,
    int need_raw,
    int need_wht,
    id<MTLBuffer> __strong * out_raw,
    id<MTLBuffer> __strong * out_wht
) {
    if (!g_p_rmsnorm_add_next_norm || !next_w || !m.bufNorm) return 0;
    uint32_t eff_wht = adaptive_wht_block(n, max_wht);
    int dual = (need_raw && need_wht && eff_wht > 1u && m.bufNormWht != nil);
    int run_wht_only = (need_wht && !need_raw && eff_wht > 1u);
    id<MTLBuffer> raw_dst = m.bufNorm;
    id<MTLBuffer> wht_dst = dual ? m.bufNormWht : m.bufNorm;
    C_NormAddNextNormParams np = {
        n,
        eps,
        layer_scalar,
        has_post_norm,
        (dual || run_wht_only) ? eff_wht : 1u,
        (dual || !run_wht_only) ? 1u : 0u,
        (dual || run_wht_only) ? 1u : 0u,
        0u
    };
    [enc setComputePipelineState:g_p_rmsnorm_add_next_norm];
    [enc setBuffer:(in_buf ?: res_buf) offset:0 atIndex:0];
    [enc setBuffer:(post_w ?: m.dummyBias) offset:0 atIndex:1];
    [enc setBuffer:res_buf offset:0 atIndex:2];
    [enc setBuffer:next_w offset:0 atIndex:3];
    [enc setBuffer:raw_dst offset:0 atIndex:4];
    [enc setBuffer:wht_dst offset:0 atIndex:5];
    [enc setBytes:&np length:sizeof(np) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (out_raw) *out_raw = raw_dst;
    if (out_wht) *out_wht = wht_dst;
    return 1;
}

static inline int prism_ggml_type_needs_iq_table(PrismMetalQuantSpec spec) {
    if (spec.mode != PRISM_METAL_QUANT_GGML) return 0;
    uint32_t gt = spec.ggml_type;
    return (gt >= 16u && gt <= 23u) || gt == 29u;
}

static inline void encode_gemv_quant_spec_off(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> x_buf,
    NSUInteger x_off,
    id<MTLBuffer> w_buf,
    id<MTLBuffer> s_buf,
    id<MTLBuffer> b_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    PrismMetalQuantSpec spec,
    uint32_t add_residual
) {
    uint32_t groups_per_row = (in_dim + group_size - 1u) / group_size;
    C_GemvQuantParams p = {
        out_dim, in_dim, group_size, groups_per_row,
        b_buf ? 1u : 0u, add_residual, 1u, spec.mode, spec.ggml_type
    };
    id<MTLComputePipelineState> pso = nil;
    uint32_t rows_per_tg = 4u;
    uint32_t tg_threads = 128u;
    if (m.weightRepackActive && spec.mode == PRISM_METAL_QUANT_GGML &&
        (spec.ggml_type == 12u || spec.ggml_type == 8u || spec.ggml_type == 14u)) {
        id<MTLBuffer> rep_w = prism_repack_lookup_locked(m, w_buf, out_dim, in_dim, spec.ggml_type);
        if (rep_w != nil) {
            id<MTLComputePipelineState> rpso = nil;
            if (spec.ggml_type == 12u && (in_dim & 255u) == 0u) rpso = g_p_gemv_q4_k_repacked;
            else if (spec.ggml_type == 8u && (in_dim & 31u) == 0u) rpso = g_p_gemv_q8_0_repacked;
            else if (spec.ggml_type == 14u && (in_dim & 255u) == 0u) rpso = g_p_gemv_q6_k_repacked;
            if (rpso != nil) {
                [enc setComputePipelineState:rpso];
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:rep_w offset:0 atIndex:1];
                [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                [enc setBuffer:y_buf offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((out_dim + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
    }
    switch (spec.mode) {
        case PRISM_METAL_QUANT_W8:
            pso = g_p_gemv_w8;
            rows_per_tg = 8u;
            tg_threads = 128u;
            break;
        case PRISM_METAL_QUANT_W4_HADAMARD_128:
            pso = g_p_gemv_w4;
            rows_per_tg = 8u;
            tg_threads = 128u;
            break;
        case PRISM_METAL_QUANT_FP8_E4M3:
        case PRISM_METAL_QUANT_FP8_UE8M0:
            pso = g_p_gemv_fp8;
            rows_per_tg = 8u;
            tg_threads = 128u;
            break;
        case PRISM_METAL_QUANT_NVFP4_E2M1:
            pso = g_p_gemv_nvfp4;
            rows_per_tg = 8u;
            tg_threads = 128u;
            break;
        default:
            if (spec.ggml_type == 12u && (in_dim & 255u) == 0u && g_p_gemv_q4_k != nil) {
                pso = g_p_gemv_q4_k;
                rows_per_tg = 8u;
                tg_threads = 128u;
            } else if (spec.ggml_type == 13u && (in_dim & 255u) == 0u && g_p_gemv_q5_k != nil) {
                pso = g_p_gemv_q5_k;
                rows_per_tg = 8u;
                tg_threads = 64u;
            } else if (spec.ggml_type == 14u && (in_dim & 255u) == 0u && g_p_gemv_q6_k != nil) {
                pso = g_p_gemv_q6_k;
                rows_per_tg = 8u;
                tg_threads = 64u;
            } else if (spec.ggml_type == 10u && (in_dim & 255u) == 0u && g_p_gemv_q2_k != nil) {
                pso = g_p_gemv_q2_k;
                rows_per_tg = 8u;
                tg_threads = 64u;
            } else if (spec.ggml_type == 11u && (in_dim & 255u) == 0u && g_p_gemv_q3_k != nil) {
                pso = g_p_gemv_q3_k;
                rows_per_tg = 8u;
                tg_threads = 64u;
            } else if (spec.ggml_type == 23u && (in_dim & 255u) == 0u && g_p_gemv_iq4_xs != nil) {
                pso = g_p_gemv_iq4_xs;
                rows_per_tg = 8u;
                tg_threads = 64u;
            } else if (spec.ggml_type == 8u && (in_dim & 31u) == 0u && g_p_gemv_q8_0 != nil) {
                pso = g_p_gemv_q8_0;
                rows_per_tg = 8u;
                tg_threads = 64u;
            } else if (spec.ggml_type == 2u && (in_dim & 31u) == 0u && g_p_gemv_q4_0 != nil) {
                pso = g_p_gemv_q4_0;
                rows_per_tg = 8u;
                tg_threads = 64u;
            } else {
                pso = g_p_gemv_ggml;
                rows_per_tg = 8u;
                tg_threads = 64u;
            }
            break;
    }
    if (!pso) {
        NSLog(@"prism_hal_metal_graph: skipping GEMV dispatch because specialized PSO is nil (mode=%u, ggml_type=%u)",
            spec.mode, spec.ggml_type);
        m.encodeError = YES;
        return;
    }
    id<MTLBuffer> iq_buf = (m.iqTableBuf ?: g_iq_table_buf);
    if (pso == g_p_gemv_ggml && prism_ggml_type_needs_iq_table(spec) && !iq_buf) {
        NSLog(@"prism_hal_metal_graph: missing IQ table buffer for GEMV ggml_type=%u", spec.ggml_type);
        m.encodeError = YES;
        return;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:w_buf offset:0 atIndex:1];
    [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
    [enc setBuffer:y_buf offset:y_off atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    if (pso == g_p_gemv_ggml) {
        [enc setBuffer:(iq_buf ?: m.dummyBias) offset:0 atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake((out_dim + rows_per_tg - 1u) / rows_per_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
}

static inline void encode_gemm_quant_batch_spec_off(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> x_buf,
    NSUInteger x_off,
    id<MTLBuffer> w_buf,
    id<MTLBuffer> s_buf,
    id<MTLBuffer> b_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t group_size,
    PrismMetalQuantSpec spec,
    uint32_t add_residual,
    uint32_t batch_size
) {
    if (batch_size <= 1u) {
        encode_gemv_quant_spec_off(
            enc, m, x_buf, x_off, w_buf, s_buf, b_buf, y_buf, y_off,
            out_dim, in_dim, group_size, spec, add_residual);
        return;
    }
    uint32_t groups_per_row = (in_dim + group_size - 1u) / group_size;
    C_GemvQuantParams p = {
        out_dim, in_dim, group_size, groups_per_row,
        b_buf ? 1u : 0u, add_residual, batch_size, spec.mode, spec.ggml_type
    };
    extern int g_test_disable_m4_tensor_ops;
    int allow_m4 = (g_test_disable_m4_tensor_ops == 0);
    if (spec.mode == PRISM_METAL_QUANT_W8 || spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) {
        int is_w4 = (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128);
        id<MTLComputePipelineState> m4_pso = is_w4 ? g_p_gemm_w4_m4 : g_p_gemm_w8_m4;
        id<MTLComputePipelineState> sgmm_pso = is_w4 ? g_p_gemm_w4_sgmm : g_p_gemm_w8_sgmm;
        /* B=2..7 stay on single-weight-read FP32-activation g_gemm_*_batch (matches GEMV < 1e-5);
         * B>=8 switch to hardware simdgroup_matrix / Metal 4 TensorOps (BM=32 tile). */
        int use_m4 = (allow_m4 && batch_size >= 8u && m4_pso != nil);
        int use_sgmm = (!use_m4 && batch_size >= 8u && sgmm_pso != nil);
        id<MTLComputePipelineState> pso = use_m4
            ? m4_pso
            : (use_sgmm ? sgmm_pso : (is_w4 ? g_p_gemm_w4_batch : g_p_gemm_w8_batch));
        if (!pso) {
            NSLog(@"prism_hal_metal_graph: skipping batch GEMM dispatch because PSO is nil (mode=%u)",
                spec.mode);
            m.encodeError = YES;
            return;
        }
        MTLSize grid = (use_m4 || use_sgmm)
            ? MTLSizeMake((out_dim + 63u) / 64u, (batch_size + 31u) / 32u, 1)
            : MTLSizeMake((out_dim + 3u) / 4u, 1, 1);
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w_buf offset:0 atIndex:1];
        [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
        [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (spec.mode == PRISM_METAL_QUANT_FP8_E4M3 || spec.mode == PRISM_METAL_QUANT_FP8_UE8M0 ||
        spec.mode == PRISM_METAL_QUANT_NVFP4_E2M1) {
        int is_nvfp4 = (spec.mode == PRISM_METAL_QUANT_NVFP4_E2M1);
        id<MTLComputePipelineState> m4_pso = is_nvfp4 ? g_p_gemm_nvfp4_m4 : g_p_gemm_fp8_m4;
        id<MTLComputePipelineState> sgmm_pso = is_nvfp4 ? g_p_gemm_nvfp4_sgmm : g_p_gemm_fp8_sgmm;
        int use_m4 = (allow_m4 && batch_size >= 8u && m4_pso != nil);
        int use_sgmm = (!use_m4 && batch_size >= 8u && sgmm_pso != nil);
        if (use_m4 || use_sgmm) {
            id<MTLComputePipelineState> pso = use_m4 ? m4_pso : sgmm_pso;
            [enc setComputePipelineState:pso];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
            [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((out_dim + 63u) / 64u, (batch_size + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }
    if (m.weightRepackActive && spec.mode == PRISM_METAL_QUANT_GGML &&
        (spec.ggml_type == 12u || spec.ggml_type == 8u || spec.ggml_type == 14u) &&
        batch_size >= 2u) {
        int rep_aligned = (spec.ggml_type == 8u) ? ((in_dim & 31u) == 0u) : ((in_dim & 255u) == 0u);
        id<MTLBuffer> rep_w = rep_aligned ? prism_repack_lookup_locked(m, w_buf, out_dim, in_dim, spec.ggml_type) : nil;
        if (rep_w != nil) {
            extern int g_enable_m4_repack_bm16;
            if (batch_size <= 4u) {
                id<MTLComputePipelineState> rpso = (spec.ggml_type == 12u)
                    ? g_p_gemm_q4_k_repacked_batch
                    : ((spec.ggml_type == 8u) ? g_p_gemm_q8_0_repacked_batch : g_p_gemm_q6_k_repacked_batch);
                if (rpso != nil) {
                    [enc setComputePipelineState:rpso];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:rep_w offset:0 atIndex:1];
                    [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                    [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 15u) / 16u, (batch_size + 7u) / 8u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
            } else if (batch_size <= 8u) {
                id<MTLComputePipelineState> sgmm_rpso = (spec.ggml_type == 12u)
                    ? g_p_gemm_q4_k_repacked_sgmm_bm8
                    : ((spec.ggml_type == 8u) ? g_p_gemm_q8_0_repacked_sgmm_bm8 : g_p_gemm_q6_k_repacked_sgmm_bm8);
                if (sgmm_rpso != nil) {
                    [enc setComputePipelineState:sgmm_rpso];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:rep_w offset:0 atIndex:1];
                    [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                    [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
            } else if (batch_size <= 16u) {
                id<MTLComputePipelineState> m4_bm16 = (allow_m4 && g_enable_m4_repack_bm16)
                    ? ((spec.ggml_type == 12u)
                        ? g_p_gemm_q4_k_repacked_m4_bm16
                        : ((spec.ggml_type == 8u) ? g_p_gemm_q8_0_repacked_m4_bm16 : g_p_gemm_q6_k_repacked_m4_bm16))
                    : nil;
                if (m4_bm16 != nil) {
                    [enc setComputePipelineState:m4_bm16];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:rep_w offset:0 atIndex:1];
                    [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                    [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 63u) / 64u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                id<MTLComputePipelineState> sgmm_rpso = (spec.ggml_type == 12u)
                    ? g_p_gemm_q4_k_repacked_sgmm_bm16
                    : ((spec.ggml_type == 8u) ? g_p_gemm_q8_0_repacked_sgmm_bm16 : g_p_gemm_q6_k_repacked_sgmm_bm16);
                if (sgmm_rpso != nil) {
                    [enc setComputePipelineState:sgmm_rpso];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:rep_w offset:0 atIndex:1];
                    [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                    [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
            } else {
                /* Empirical Apple M5 Pro routing: Q4_K m4_bm32 wins from B>=17 (+11% at B=32);
                 * Q8_0/Q6_K sgmm_bm16 (BK=128, 2D grid) wins at B=17..32 (+11-13% vs m4_bm32, +12-33% vs raw_m4),
                 * while m4_bm32 halves weight reads for prefill batches B>=33. */
                int prefer_m4_bm32 = allow_m4 && (spec.ggml_type == 12u || batch_size >= 33u);
                id<MTLComputePipelineState> m4_bm32 = prefer_m4_bm32
                    ? ((spec.ggml_type == 12u)
                        ? g_p_gemm_q4_k_repacked_m4
                        : ((spec.ggml_type == 8u) ? g_p_gemm_q8_0_repacked_m4 : g_p_gemm_q6_k_repacked_m4))
                    : nil;
                if (m4_bm32 != nil) {
                    [enc setComputePipelineState:m4_bm32];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:rep_w offset:0 atIndex:1];
                    [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                    [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 63u) / 64u, (batch_size + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                id<MTLComputePipelineState> sgmm_rpso = (spec.ggml_type == 12u)
                    ? g_p_gemm_q4_k_repacked_sgmm_bm16
                    : ((spec.ggml_type == 8u) ? g_p_gemm_q8_0_repacked_sgmm_bm16 : g_p_gemm_q6_k_repacked_sgmm_bm16);
                if (sgmm_rpso != nil) {
                    [enc setComputePipelineState:sgmm_rpso];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:rep_w offset:0 atIndex:1];
                    [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                    [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                    [enc setBuffer:y_buf offset:y_off atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, (batch_size + 15u) / 16u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
            }
        }
    }
    if (spec.mode == PRISM_METAL_QUANT_GGML && batch_size >= 2u && in_dim > 0u) {
        uint32_t gt = spec.ggml_type;
        if (batch_size <= 4u) {
            id<MTLComputePipelineState> fast4 = nil;
            if (gt == 14u && (in_dim & 255u) == 0u) fast4 = g_p_gemm_q6_k_batch;
            else if (gt == 13u && (in_dim & 255u) == 0u) fast4 = g_p_gemm_q5_k_batch;
            else if (gt == 2u && (in_dim & 31u) == 0u) fast4 = g_p_gemm_q4_0_batch;
            if (fast4 != nil) {
                [enc setComputePipelineState:fast4];
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:w_buf offset:0 atIndex:1];
                [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                [enc setBuffer:y_buf offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((out_dim + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        int is_k_quant = (gt == 12u || gt == 13u || gt == 14u);
        int is_m4_blk32 = (gt == 0u || gt == 1u || gt == 30u || gt == 2u || gt == 8u);
        int is_blk32 = (is_m4_blk32 || gt == 3u || gt == 6u || gt == 7u);
        int is_scalar_dense = (gt == 0u || gt == 1u || gt == 30u);
        int bm_quant_ok = (is_k_quant && (in_dim & 255u) == 0u) ||
                          ((gt == 2u || gt == 3u || gt == 6u || gt == 7u || gt == 8u) && (in_dim & 31u) == 0u);
        int bm_small_ok = (bm_quant_ok && batch_size >= 5u) || (is_scalar_dense && batch_size >= 8u);
        if (batch_size >= 5u && batch_size <= 8u && bm_small_ok && g_p_gemm_ggml_sgmm_bm8 != nil) {
            [enc setComputePipelineState:g_p_gemm_ggml_sgmm_bm8];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
            [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (batch_size >= 9u && batch_size <= 16u && bm_small_ok && g_p_gemm_ggml_sgmm_bm16 != nil) {
            [enc setComputePipelineState:g_p_gemm_ggml_sgmm_bm16];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
            [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (batch_size >= 8u) {
            int m4_ok = (is_k_quant && (in_dim & 255u) == 0u) || (is_m4_blk32 && (in_dim & 31u) == 0u);
            int sgmm_ok = (is_k_quant && (in_dim & 255u) == 0u) || (is_blk32 && (in_dim & 31u) == 0u);
            id<MTLComputePipelineState> pso = nil;
            if (allow_m4 && m4_ok && g_p_gemm_ggml_m4 != nil) {
                pso = g_p_gemm_ggml_m4;
            } else if (sgmm_ok && g_p_gemm_ggml_sgmm != nil) {
                pso = g_p_gemm_ggml_sgmm;
            }
            if (pso != nil) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:w_buf offset:0 atIndex:1];
                [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
                [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
                [enc setBuffer:y_buf offset:y_off atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((out_dim + 63u) / 64u, (batch_size + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
    }
    if (spec.mode == PRISM_METAL_QUANT_GGML && batch_size >= 2u && batch_size <= 7u && in_dim > 0u) {
        id<MTLComputePipelineState> fast_b = nil;
        if (spec.ggml_type == 12u && (in_dim & 255u) == 0u && g_p_gemm_q4_k_batch != nil) {
            fast_b = g_p_gemm_q4_k_batch;
        } else if (spec.ggml_type == 8u && (in_dim & 31u) == 0u && g_p_gemm_q8_0_batch != nil) {
            fast_b = g_p_gemm_q8_0_batch;
        } else if (spec.ggml_type == 14u && (in_dim & 255u) == 0u && g_p_gemm_q6_k_batch != nil) {
            fast_b = g_p_gemm_q6_k_batch;
        } else if (spec.ggml_type == 13u && (in_dim & 255u) == 0u && g_p_gemm_q5_k_batch != nil) {
            fast_b = g_p_gemm_q5_k_batch;
        } else if (spec.ggml_type == 2u && (in_dim & 31u) == 0u && g_p_gemm_q4_0_batch != nil) {
            fast_b = g_p_gemm_q4_0_batch;
        } else if (spec.ggml_type == 0u && (in_dim & 3u) == 0u && g_p_gemm_f32_batch != nil) {
            fast_b = g_p_gemm_f32_batch;
        }
        if (fast_b != nil) {
            [enc setComputePipelineState:fast_b];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:w_buf offset:0 atIndex:1];
            [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
            [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((out_dim + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }
    id<MTLComputePipelineState> pso = g_p_gemm_ggml_batch;
    if (spec.mode == PRISM_METAL_QUANT_FP8_E4M3 || spec.mode == PRISM_METAL_QUANT_FP8_UE8M0) {
        pso = g_p_gemm_fp8_batch;
    } else if (spec.mode == PRISM_METAL_QUANT_NVFP4_E2M1) {
        pso = g_p_gemm_nvfp4_batch;
    }
    if (!pso) {
        NSLog(@"prism_hal_metal_graph: skipping batch GEMM dispatch because PSO is nil");
        m.encodeError = YES;
        return;
    }
    id<MTLBuffer> iq_buf = (m.iqTableBuf ?: g_iq_table_buf);
    if (pso == g_p_gemm_ggml_batch && prism_ggml_type_needs_iq_table(spec) && !iq_buf) {
        NSLog(@"prism_hal_metal_graph: missing IQ table buffer for batch GEMM ggml_type=%u", spec.ggml_type);
        m.encodeError = YES;
        return;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:w_buf offset:0 atIndex:1];
    [enc setBuffer:(s_buf ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:(b_buf ?: m.dummyBias) offset:0 atIndex:3];
    [enc setBuffer:y_buf offset:y_off atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    if (pso == g_p_gemm_ggml_batch) {
        [enc setBuffer:(iq_buf ?: m.dummyBias) offset:0 atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 3u) / 4u, (batch_size + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void encode_rope_kv_with_inv_freq(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    PrismMetalLayerBuffers* kv_lb,
    id<MTLBuffer> q_buf_used,
    id<MTLBuffer> k_buf_used,
    NSUInteger k_off_used,
    id<MTLBuffer> v_buf_used,
    NSUInteger v_off_used,
    uint32_t pos,
    uint32_t q_stride,
    uint32_t kv_stride,
    const uint32_t* rerank_rope_pos,
    uint32_t batch_size,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t l_kv_heads = kv_lb.numKvHeads;
    uint32_t l_head_dim = lb.headDim;
    uint32_t qk_flags = (lb.qNorm ? 1u : 0u) | (lb.kNorm ? 2u : 0u)
        | ((c.attn_flags & 1u) ? 4u : 0u)
        | ((c.attn_flags & 4u) ? 8u : 0u)
        | ((c.attn_flags & 16u) ? 16u : 0u)
        | ((lb.partialRotaryDim == PRISM_METAL_PARTIAL_ROTARY_NOPE) ? 32u : 0u);
    id<MTLBuffer> inv_freq_buf = (lb.slidingWindow > 0u) ? m.ropeInvFreqLocal : m.ropeInvFreqGlobal;
    uint32_t use_inv = (inv_freq_buf != nil && c.rope_inv_freq_len > 0u) ? 1u : 0u;
    uint32_t inv_len = use_inv ? c.rope_inv_freq_len : 0u;
    float attn_factor = (lb.slidingWindow == 0u && c.rope_attn_factor > 0.0f) ? c.rope_attn_factor : 1.0f;

    uint32_t q_dim = c.num_q_heads * l_head_dim;
    uint32_t kv_dim = l_kv_heads * l_head_dim;
    if (lb.qNorm && lb.qNormLen == q_dim && q_dim != l_head_dim) {
        C_NormParams qnp = { q_dim, c.rms_norm_eps, 1u, q_stride };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:q_buf_used offset:0 atIndex:0];
        [enc setBuffer:lb.qNorm offset:0 atIndex:1];
        [enc setBuffer:q_buf_used offset:0 atIndex:2];
        [enc setBytes:&qnp length:sizeof(qnp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qk_flags &= ~1u;
    }
    if (lb.kvSourceLayer < 0 && lb.kNorm && lb.kNormLen == kv_dim && kv_dim != l_head_dim) {
        C_NormParams knp = { kv_dim, c.rms_norm_eps, 1u, kv_stride };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:k_buf_used offset:k_off_used atIndex:0];
        [enc setBuffer:lb.kNorm offset:0 atIndex:1];
        [enc setBuffer:k_buf_used offset:k_off_used atIndex:2];
        [enc setBytes:&knp length:sizeof(knp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        qk_flags &= ~2u;
    }

    C_RopeKvParams rp = {
        c.num_q_heads, l_kv_heads, l_head_dim, lb.partialRotaryDim,
        pos, lb.ropeTheta, c.rms_norm_eps, qk_flags, q_stride, kv_stride,
        rerank_rope_pos ? 1u : 0u, kv_lb.kvCap, lb.slidingWindow,
        mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1,
        use_inv, inv_len, attn_factor,
        m.kvDtype, m.activeKvSlot * kv_lb.kvCap
    };
    [enc setComputePipelineState:g_p_rope_kv];
    [enc setBuffer:q_buf_used offset:0 atIndex:0];
    [enc setBuffer:k_buf_used offset:k_off_used atIndex:1];
    [enc setBuffer:v_buf_used offset:v_off_used atIndex:2];
    [enc setBuffer:(lb.qNorm ?: m.dummyBias) offset:0 atIndex:3];
    [enc setBuffer:(lb.kNorm ?: m.dummyBias) offset:0 atIndex:4];
    [enc setBuffer:kv_lb.kCache offset:0 atIndex:5];
    [enc setBuffer:kv_lb.vCache offset:0 atIndex:6];
    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
    if (rerank_rope_pos) {
        [enc setBytes:rerank_rope_pos length:(size_t)batch_size * sizeof(uint32_t) atIndex:8];
    } else {
        [enc setBuffer:m.dummyBias offset:0 atIndex:8];
    }
    [enc setBuffer:kv_lb.kScale offset:0 atIndex:9];
    [enc setBuffer:kv_lb.vScale offset:0 atIndex:10];
    [enc setBuffer:(inv_freq_buf ?: m.dummyBias) offset:0 atIndex:11];
    uint32_t rope_heads = (lb.kvSourceLayer >= 0) ? c.num_q_heads : (c.num_q_heads + l_kv_heads);
    [enc dispatchThreadgroups:MTLSizeMake(rope_heads, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static inline void encode_act_mul_wht_dispatch(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> gate_buf,
    id<MTLBuffer> up_buf,
    NSUInteger up_off,
    id<MTLBuffer> out_buf,
    uint32_t l_inter,
    uint32_t batch_size,
    uint32_t down_wht,
    uint32_t act_kind,
    float swiglu_limit,
    int is_fused
) {
    if (is_fused) {
        C_ActWhtParams sp = { l_inter, down_wht, act_kind, l_inter, swiglu_limit, 0u, 0u, 0u };
        [enc setComputePipelineState:g_p_act_wht];
        [enc setBuffer:gate_buf offset:0 atIndex:0];
        [enc setBuffer:gate_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        if (down_wht > 1u && (l_inter % down_wht) == 0u) {
            uint32_t tg = (down_wht >= 64u) ? 64u : 32u;
            [enc dispatchThreadgroups:MTLSizeMake(l_inter / down_wht, batch_size, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        } else {
            uint32_t tg = 128u;
            [enc dispatchThreadgroups:MTLSizeMake((l_inter + tg - 1u) / tg, batch_size, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        return;
    }
    uint32_t total_n = batch_size * l_inter;
    C_ActWhtParams sp = { total_n, down_wht, act_kind, 0u, swiglu_limit, 0u, 0u, 0u };
    [enc setComputePipelineState:g_p_act_wht];
    [enc setBuffer:gate_buf offset:0 atIndex:0];
    [enc setBuffer:up_buf offset:up_off atIndex:1];
    [enc setBuffer:out_buf offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    if (down_wht > 1u && (total_n % down_wht) == 0u) {
        uint32_t tg = (down_wht >= 64u) ? 64u : 32u;
        [enc dispatchThreadgroups:MTLSizeMake(total_n / down_wht, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        uint32_t tg = 128u;
        [enc dispatchThreadgroups:MTLSizeMake((total_n + tg - 1u) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

static inline void encode_vec_add_f32(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> dst,
    NSUInteger dst_off,
    id<MTLBuffer> src,
    NSUInteger src_off,
    uint32_t n
) {
    [enc setComputePipelineState:g_p_add_f32];
    [enc setBuffer:dst offset:dst_off atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    uint32_t tg = (n < 256u) ? n : 256u;
    if (tg == 0u) tg = 1u;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static inline void encode_lm_head_projection(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> norm_buf
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    if (m.lmHeadW) {
        uint32_t lm_gs = (m.lmHeadGroupSize > 0u) ? m.lmHeadGroupSize : c.group_size;
        encode_gemv_quant_spec_off(
            enc, m, norm_buf, 0u, m.lmHeadW, m.lmHeadS, nil, m.bufLogits, 0u,
            c.vocab_size, h, lm_gs, m.lmHeadQuant, 0u);
    } else if (m.embedF16) {
        C_GemvF16Params pf = { c.vocab_size, h };
        [enc setComputePipelineState:g_p_gemv_f16];
        [enc setBuffer:norm_buf offset:0 atIndex:0];
        [enc setBuffer:m.embedF16 offset:0 atIndex:1];
        [enc setBuffer:m.bufLogits offset:0 atIndex:2];
        [enc setBytes:&pf length:sizeof(pf) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        m.encodeError = YES;
    }
}

static inline void encode_argmax_f32_off(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> logits_buf,
    NSUInteger logits_off,
    uint32_t argmax_slot,
    uint32_t vocab_size
) {
    extern int g_test_disable_2stage_argmax;
    NSUInteger out_off = (NSUInteger)argmax_slot * sizeof(uint32_t);
    if (g_test_disable_2stage_argmax == 0 && g_p_argmax_stage1 && g_p_argmax_stage2 && m.bufArgmaxScratch) {
        uint32_t num_tgs = (vocab_size + 255u) / 256u;
        if (num_tgs == 0u) num_tgs = 1u;
        if (num_tgs > 64u) num_tgs = 64u;
        NSUInteger idx_scratch_off = 64u * sizeof(float);
        [enc setComputePipelineState:g_p_argmax_stage1];
        [enc setBuffer:logits_buf offset:logits_off atIndex:0];
        [enc setBuffer:m.bufArgmaxScratch offset:0 atIndex:1];
        [enc setBuffer:m.bufArgmaxScratch offset:idx_scratch_off atIndex:2];
        [enc setBytes:&vocab_size length:sizeof(vocab_size) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:g_p_argmax_stage2];
        [enc setBuffer:m.bufArgmaxScratch offset:0 atIndex:0];
        [enc setBuffer:m.bufArgmaxScratch offset:idx_scratch_off atIndex:1];
        [enc setBuffer:m.bufArgmax offset:out_off atIndex:2];
        [enc setBytes:&num_tgs length:sizeof(num_tgs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    [enc setComputePipelineState:g_p_argmax];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:m.bufArgmax offset:out_off atIndex:1];
    [enc setBytes:&vocab_size length:sizeof(vocab_size) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline int ensure_argmax_batch_scratch_locked(PrismMetalGraphModel* m, uint32_t req_rows) {
    if (!m || req_rows == 0u) return 0;
    if (m.bufArgmaxScratch && m.argmaxScratchRows >= req_rows) return 1;
    uint32_t new_rows = (req_rows < 16u) ? 16u : req_rows;
    if (new_rows < m.argmaxScratchRows) new_rows = m.argmaxScratchRows;
    size_t bytes = (size_t)new_rows * 64u * (sizeof(float) + sizeof(uint32_t));
    id<MTLBuffer> nb = [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!nb) return 0;
    m.bufArgmaxScratch = nb;
    m.argmaxScratchRows = new_rows;
    return 1;
}

static inline int ensure_sample_batch_scratch_locked(PrismMetalGraphModel* m, uint32_t req_rows) {
    if (!m || req_rows == 0u) return 0;
    if (m.bufBatchSamplePartVals && m.bufBatchSamplePartIdx && m.bufBatchSampleParams &&
        m.batchSampleRowsCap >= req_rows) {
        return 1;
    }
    uint32_t new_rows = (req_rows < 16u) ? 16u : req_rows;
    if (new_rows < m.batchSampleRowsCap) new_rows = m.batchSampleRowsCap;
    id<MTLBuffer> bVals = [g_dev newBufferWithLength:(size_t)new_rows * PRISM_METAL_SAMPLE_PART_VALS_LEN * sizeof(float)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> bIdx = [g_dev newBufferWithLength:(size_t)new_rows * PRISM_METAL_SAMPLE_PART_IDX_LEN * sizeof(uint32_t)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPar = [g_dev newBufferWithLength:(size_t)new_rows * sizeof(C_BatchSampleRowParams)
                                            options:MTLResourceStorageModeShared];
    if (!bVals || !bIdx || !bPar) return 0;
    m.bufBatchSamplePartVals = bVals;
    m.bufBatchSamplePartIdx = bIdx;
    m.bufBatchSampleParams = bPar;
    m.batchSampleRowsCap = new_rows;
    return 1;
}

static inline int encode_argmax_f32_batch_2d(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> logits_buf,
    uint32_t vocab_size,
    uint32_t num_rows,
    float inline_softcap
) {
    extern int g_test_disable_2stage_argmax;
    if (g_test_disable_2stage_argmax != 0 || !g_p_argmax_stage1_batch || !g_p_argmax_stage2_batch ||
        !m.bufArgmaxScratch || m.argmaxScratchRows < num_rows || num_rows == 0u) {
        return 0;
    }
    uint32_t num_tgs = (vocab_size + 255u) / 256u;
    if (num_tgs == 0u) num_tgs = 1u;
    if (num_tgs > 64u) num_tgs = 64u;
    NSUInteger idx_off = (NSUInteger)num_rows * 64u * sizeof(float);
    C_ArgmaxBatchParams ap = { vocab_size, num_rows, num_tgs, inline_softcap };

    [enc setComputePipelineState:g_p_argmax_stage1_batch];
    [enc setBuffer:logits_buf offset:0 atIndex:0];
    [enc setBuffer:m.bufArgmaxScratch offset:0 atIndex:1];
    [enc setBuffer:m.bufArgmaxScratch offset:idx_off atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, num_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:g_p_argmax_stage2_batch];
    [enc setBuffer:m.bufArgmaxScratch offset:0 atIndex:0];
    [enc setBuffer:m.bufArgmaxScratch offset:idx_off atIndex:1];
    [enc setBuffer:m.bufArgmax offset:0 atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, num_rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    return 1;
}

static inline int encode_sample_logits_batch_2d(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> logits_buf,
    uint32_t num_rows,
    const PrismMetalSampleParams* params_arr,
    const uint32_t* hist_offs,
    const uint32_t* mask_offs,
    const uint32_t* eff_masks,
    float inline_softcap
) {
    if (!g_p_sample_stage1_batch || !g_p_sample_stage2_batch ||
        !m.bufBatchSamplePartVals || !m.bufBatchSamplePartIdx || !m.bufBatchSampleParams ||
        m.batchSampleRowsCap < num_rows || num_rows == 0u) {
        return 0;
    }
    C_BatchSampleRowParams* dst = (C_BatchSampleRowParams*)[m.bufBatchSampleParams contents];
    for (uint32_t o = 0u; o < num_rows; ++o) {
        const PrismMetalSampleParams* sp = &params_arr[o];
        dst[o] = (C_BatchSampleRowParams){
            sp->rng_seed,
            m.cfg.vocab_size,
            sp->temperature,
            sp->top_p,
            sp->min_p,
            sp->top_k,
            sp->repetition_penalty,
            sp->frequency_penalty,
            sp->history_len,
            eff_masks[o],
            (sp->history_len > 0u && m.bufSampleHistory) ? hist_offs[o] : 0u,
            (eff_masks[o] > 0u && m.bufSampleMask) ? mask_offs[o] : 0u,
            inline_softcap,
            0u,
            0u
        };
    }
    id<MTLBuffer> hist_buf = m.bufSampleHistory ?: m.dummyBias;
    id<MTLBuffer> mask_buf = m.bufSampleMask ?: m.dummyBias;

    [enc setComputePipelineState:g_p_sample_stage1_batch];
    [enc setBuffer:logits_buf offset:0 atIndex:0];
    [enc setBuffer:hist_buf offset:0 atIndex:1];
    [enc setBuffer:mask_buf offset:0 atIndex:2];
    [enc setBuffer:m.bufBatchSamplePartVals offset:0 atIndex:3];
    [enc setBuffer:m.bufBatchSamplePartIdx offset:0 atIndex:4];
    [enc setBuffer:m.bufBatchSampleParams offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(PRISM_METAL_SAMPLE_NUM_TGS, num_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(PRISM_METAL_SAMPLE_TG_SIZE, 1, 1)];

    [enc setComputePipelineState:g_p_sample_stage2_batch];
    [enc setBuffer:logits_buf offset:0 atIndex:0];
    [enc setBuffer:hist_buf offset:0 atIndex:1];
    [enc setBuffer:mask_buf offset:0 atIndex:2];
    [enc setBuffer:m.bufBatchSamplePartVals offset:0 atIndex:3];
    [enc setBuffer:m.bufBatchSamplePartIdx offset:0 atIndex:4];
    [enc setBuffer:m.bufBatchSampleOut offset:0 atIndex:5];
    [enc setBuffer:m.bufBatchSampleParams offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, num_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(PRISM_METAL_SAMPLE_TG_SIZE, 1, 1)];
    return 1;
}

static inline int ensure_ple_batch_buffers_locked(PrismMetalGraphModel* m, uint32_t req_cap) {
    if (!m || m.cfg.ple_dim == 0u || req_cap == 0u) return 0;
    if (m.pleBatchCap >= req_cap && m.bufPleTokBatch && m.bufPleCtxBatch &&
        m.bufPleGateBatch && m.bufPleActBatch) {
        return 1;
    }
    uint32_t new_cap = (req_cap < 64u) ? 64u : req_cap;
    if (new_cap < m.pleBatchCap) new_cap = m.pleBatchCap;
    size_t total_ple = (size_t)m.cfg.num_layers * (size_t)m.cfg.ple_dim;
    id<MTLBuffer> bTok = [g_dev newBufferWithLength:(size_t)new_cap * total_ple * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCtx = [g_dev newBufferWithLength:(size_t)new_cap * total_ple * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bGate = [g_dev newBufferWithLength:(size_t)new_cap * (size_t)m.cfg.ple_dim * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bAct = [g_dev newBufferWithLength:(size_t)new_cap * (size_t)m.cfg.ple_dim * sizeof(float) options:MTLResourceStorageModeShared];
    if (!bTok || !bCtx || !bGate || !bAct) return 0;
    m.bufPleTokBatch = bTok;
    m.bufPleCtxBatch = bCtx;
    m.bufPleGateBatch = bGate;
    m.bufPleActBatch = bAct;
    m.pleBatchCap = new_cap;
    return 1;
}

static inline void encode_ple_table_lookup(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    const uint32_t* token_ids,
    uint32_t batch_size,
    id<MTLBuffer> dst_buf
) {
    if (!m.pleTableBuf || !g_p_ple_table_lookup || !dst_buf || !token_ids || batch_size == 0u) return;
    uint32_t row_elems = m.cfg.num_layers * m.cfg.ple_dim;
    C_PleTableLookupParams lp = {
        m.pleTableNumRows,
        row_elems,
        m.pleTableGgmlType,
        batch_size,
        m.pleTableEmbedScale,
        0u
    };
    [enc setComputePipelineState:g_p_ple_table_lookup];
    [enc setBuffer:m.pleTableBuf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:0 atIndex:1];
    [enc setBytes:token_ids length:(size_t)batch_size * sizeof(uint32_t) atIndex:2];
    [enc setBytes:&lp length:sizeof(lp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((row_elems + 255u) / 256u, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void encode_embed_lookup_single(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> dst_buf,
    uint32_t token_id,
    uint32_t hc_count,
    float emb_scale
) {
    uint32_t h = m.cfg.hidden_size;
    if (m.embedGgmlW != nil && g_p_embed_ggml != nil) {
        C_PleTableLookupParams lp = {
            m.cfg.vocab_size,
            h,
            m.embedGgmlType,
            1u,
            emb_scale,
            hc_count
        };
        [enc setComputePipelineState:g_p_embed_ggml];
        [enc setBuffer:m.embedGgmlW offset:0 atIndex:0];
        [enc setBuffer:dst_buf offset:0 atIndex:1];
        [enc setBytes:&token_id length:sizeof(token_id) atIndex:2];
        [enc setBytes:&lp length:sizeof(lp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((h + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (!m.embedF16) {
        m.encodeError = YES;
        return;
    }
    if (hc_count > 1u) {
        [enc setComputePipelineState:g_p_q4_embed];
        [enc setBuffer:m.embedF16 offset:0 atIndex:0];
        [enc setBuffer:dst_buf offset:0 atIndex:1];
        [enc setBytes:&token_id length:sizeof(token_id) atIndex:2];
        [enc setBytes:&h length:sizeof(h) atIndex:3];
        [enc setBytes:&hc_count length:sizeof(hc_count) atIndex:4];
        [enc setBytes:&emb_scale length:sizeof(emb_scale) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(h, 1, 1) threadsPerThreadgroup:MTLSizeMake(h < 256u ? h : 256u, 1, 1)];
    } else {
        [enc setComputePipelineState:g_p_embed];
        [enc setBuffer:m.embedF16 offset:0 atIndex:0];
        [enc setBuffer:dst_buf offset:0 atIndex:1];
        [enc setBytes:&token_id length:sizeof(token_id) atIndex:2];
        [enc setBytes:&h length:sizeof(h) atIndex:3];
        [enc setBytes:&emb_scale length:sizeof(emb_scale) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(h, 1, 1) threadsPerThreadgroup:MTLSizeMake(h < 256u ? h : 256u, 1, 1)];
    }
}

static inline void encode_embed_lookup_batch(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> dst_buf,
    const uint32_t* token_ids,
    uint32_t batch_size,
    uint32_t hc_count,
    float emb_scale
) {
    uint32_t h = m.cfg.hidden_size;
    if (m.embedGgmlW != nil && g_p_embed_batch_ggml != nil) {
        C_PleTableLookupParams lp = {
            m.cfg.vocab_size,
            h,
            m.embedGgmlType,
            batch_size,
            emb_scale,
            hc_count
        };
        [enc setComputePipelineState:g_p_embed_batch_ggml];
        [enc setBuffer:m.embedGgmlW offset:0 atIndex:0];
        [enc setBuffer:dst_buf offset:0 atIndex:1];
        [enc setBytes:token_ids length:(size_t)batch_size * sizeof(uint32_t) atIndex:2];
        [enc setBytes:&lp length:sizeof(lp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((h + 255u) / 256u, batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (!m.embedF16) {
        m.encodeError = YES;
        return;
    }
    if (hc_count > 1u) {
        [enc setComputePipelineState:g_p_q4_embed_batch];
        [enc setBuffer:m.embedF16 offset:0 atIndex:0];
        [enc setBuffer:dst_buf offset:0 atIndex:1];
        [enc setBytes:token_ids length:(size_t)batch_size * sizeof(uint32_t) atIndex:2];
        [enc setBytes:&h length:sizeof(h) atIndex:3];
        [enc setBytes:&hc_count length:sizeof(hc_count) atIndex:4];
        [enc setBytes:&emb_scale length:sizeof(emb_scale) atIndex:5];
        [enc setBytes:&batch_size length:sizeof(batch_size) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(h, batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(h < 64u ? h : 64u, batch_size < 4u ? batch_size : 4u, 1)];
    } else {
        [enc setComputePipelineState:g_p_embed_batch];
        [enc setBuffer:m.embedF16 offset:0 atIndex:0];
        [enc setBuffer:dst_buf offset:0 atIndex:1];
        [enc setBytes:token_ids length:(size_t)batch_size * sizeof(uint32_t) atIndex:2];
        [enc setBytes:&h length:sizeof(h) atIndex:3];
        [enc setBytes:&batch_size length:sizeof(batch_size) atIndex:4];
        [enc setBytes:&emb_scale length:sizeof(emb_scale) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(h, batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(h < 64u ? h : 64u, batch_size < 4u ? batch_size : 4u, 1)];
    }
}

#endif /* PRISM_HAL_METAL_RUNTIME_EXT_H */
