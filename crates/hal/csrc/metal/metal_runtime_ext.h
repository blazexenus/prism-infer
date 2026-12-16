#ifndef PRISM_HAL_METAL_RUNTIME_EXT_H
#define PRISM_HAL_METAL_RUNTIME_EXT_H

#import "metal_common.h"
#import "metal_quant_desc.h"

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
        uint32_t tg = (blk >= 64u) ? 64u : 32u;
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
    int run_wht_directly = need_wht && !need_raw;
    C_NormParams np = { n, eps, run_wht_directly ? eff_wht : 1u };
    [enc setComputePipelineState:g_p_rmsnorm];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:norm_w offset:0 atIndex:1];
    [enc setBuffer:m.bufNorm offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (need_raw && need_wht && eff_wht > 1u && m.bufNormWht) {
        encode_copy_wht_batch(enc, m.bufNorm, m.bufNormWht, n, batch_size, eff_wht);
        *out_raw = m.bufNorm;
        *out_wht = m.bufNormWht;
        return;
    }
    *out_raw = m.bufNorm;
    *out_wht = m.bufNorm;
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
    switch (spec.mode) {
        case PRISM_METAL_QUANT_W8:
            pso = g_p_gemv_w8;
            rows_per_tg = 8u;
            tg_threads = 64u;
            break;
        case PRISM_METAL_QUANT_W4_HADAMARD_128:
            pso = g_p_gemv_w4;
            rows_per_tg = 8u;
            tg_threads = 64u;
            break;
        case PRISM_METAL_QUANT_FP8_E4M3:
        case PRISM_METAL_QUANT_FP8_UE8M0:
            pso = g_p_gemv_fp8;
            rows_per_tg = 8u;
            tg_threads = 64u;
            break;
        case PRISM_METAL_QUANT_NVFP4_E2M1:
            pso = g_p_gemv_nvfp4;
            rows_per_tg = 8u;
            tg_threads = 64u;
            break;
        default:
            if (spec.ggml_type == 12u && (in_dim & 255u) == 0u && g_p_gemv_q4_k != nil) {
                pso = g_p_gemv_q4_k;
                rows_per_tg = 8u;
                tg_threads = 64u;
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
    if (spec.mode == PRISM_METAL_QUANT_GGML && batch_size >= 8u && in_dim > 0u) {
        uint32_t gt = spec.ggml_type;
        int is_k_quant = (gt == 12u || gt == 13u || gt == 14u);
        int is_m4_blk32 = (gt == 0u || gt == 1u || gt == 30u || gt == 2u || gt == 8u);
        int is_blk32 = (is_m4_blk32 || gt == 3u || gt == 6u || gt == 7u);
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
        C_NormParams qnp = { q_dim, c.rms_norm_eps, 1u };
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
        C_NormParams knp = { kv_dim, c.rms_norm_eps, 1u };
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
        C_ActWhtParams sp = { l_inter, down_wht, act_kind, l_inter, swiglu_limit };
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
    C_ActWhtParams sp = { total_n, down_wht, act_kind, 0u, swiglu_limit };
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
    } else {
        C_GemvF16Params pf = { c.vocab_size, h };
        [enc setComputePipelineState:g_p_gemv_f16];
        [enc setBuffer:norm_buf offset:0 atIndex:0];
        [enc setBuffer:m.embedF16 offset:0 atIndex:1];
        [enc setBuffer:m.bufLogits offset:0 atIndex:2];
        [enc setBytes:&pf length:sizeof(pf) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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

#endif /* PRISM_HAL_METAL_RUNTIME_EXT_H */
