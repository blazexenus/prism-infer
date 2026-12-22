#ifndef PRISM_HAL_METAL_RUNTIME_MOE_H
#define PRISM_HAL_METAL_RUNTIME_MOE_H

#import "metal_runtime_ext.h"
#import "metal_runtime_ext_moe.h"

static inline uint32_t effective_mlp_act_kind(PrismMetalModelConfig c) {
    if ((c.attn_flags & PRISM_ATTN_FLAG_GPT_OSS_SWIGLU) != 0u && c.act_kind == PRISM_METAL_ACT_SWIGLU) {
        return 2u;
    }
    return c.act_kind;
}

#import "metal_runtime_moe_gather.h"

static inline void encode_moe_experts_token_at_off(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> in_buf,
    NSUInteger in_off,
    id<MTLBuffer> out_buf,
    NSUInteger out_off
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t mi = c.moe_inter_dim;
    uint32_t tk = c.moe_top_k;
    uint32_t eff_act = effective_mlp_act_kind(c);
    PrismMetalQuantSpec gu = lb.moeGuQuant;
    PrismMetalQuantSpec dn = lb.moeDnQuant;
    uint32_t g_h = (h + c.group_size - 1u) / c.group_size;
    C_MoeQP gu_p = { mi, h, c.group_size, g_h, tk, eff_act, gu.mode, gu.ggml_type, c.swiglu_limit };
    int gu_legacy = (gu.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || gu.mode == PRISM_METAL_QUANT_W8);
    id<MTLBuffer> iq_buf = (m.iqTableBuf ?: g_iq_table_buf);
    if (!gu_legacy && prism_ggml_type_needs_iq_table(gu) && !iq_buf) {
        NSLog(@"prism_hal_metal_graph: missing IQ table buffer for MoE gate_up ggml_type=%u", gu.ggml_type);
        return;
    }
    if (gu_legacy) {
        [enc setComputePipelineState:(gu.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? g_p_moe_gu_w4 : g_p_moe_gu_w8)];
    } else {
        [enc setComputePipelineState:g_p_moe_gu_ext];
    }
    [enc setBuffer:in_buf offset:in_off atIndex:0];
    [enc setBuffer:lb.moeGateUpW offset:0 atIndex:1];
    [enc setBuffer:(lb.moeGateUpS ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:3];
    [enc setBuffer:m.bufMoeAct offset:0 atIndex:4];
    [enc setBytes:&gu_p length:sizeof(gu_p) atIndex:5];
    if (!gu_legacy) {
        uint32_t ext_flags[4] = {
            lb.moeGateBias ? 1u : 0u,
            lb.moeUpBias ? 1u : 0u,
            lb.moeInterleavedGateUp ? 1u : 0u,
            0u
        };
        [enc setBuffer:(iq_buf ?: m.dummyBias) offset:0 atIndex:6];
        [enc setBuffer:(lb.moeGateBias ?: m.dummyBias) offset:0 atIndex:7];
        [enc setBuffer:(lb.moeUpBias ?: m.dummyBias) offset:0 atIndex:8];
        [enc setBytes:ext_flags length:sizeof(ext_flags) atIndex:9];
    }
    [enc dispatchThreadgroups:MTLSizeMake((mi + 3u) / 4u, tk, 1)
        threadsPerThreadgroup:MTLSizeMake(gu_legacy ? 64u : 128u, 1, 1)];

    if (prism_quant_spec_uses_wht(dn) && lb.moeDownWht > 1u && (mi % lb.moeDownWht) == 0u) {
        uint32_t total_act = tk * mi;
        uint32_t blk = lb.moeDownWht;
        uint32_t tg = (blk == 128u) ? 32u : (blk >= 64u ? 64u : 32u);
        [enc setComputePipelineState:g_p_wht];
        [enc setBuffer:m.bufMoeAct offset:0 atIndex:0];
        [enc setBytes:&total_act length:sizeof(total_act) atIndex:1];
        [enc setBytes:&blk length:sizeof(blk) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(total_act / blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    uint32_t g_m = (mi + c.group_size - 1u) / c.group_size;
    C_MoeQP dn_p = { h, mi, c.group_size, g_m, tk, eff_act, dn.mode, dn.ggml_type, c.swiglu_limit };
    int dn_legacy = (dn.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 || dn.mode == PRISM_METAL_QUANT_W8);
    if (!dn_legacy && prism_ggml_type_needs_iq_table(dn) && !iq_buf) {
        NSLog(@"prism_hal_metal_graph: missing IQ table buffer for MoE down ggml_type=%u", dn.ggml_type);
        return;
    }
    if (dn_legacy) {
        [enc setComputePipelineState:(dn.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? g_p_moe_dn_w4 : g_p_moe_dn_w8)];
    } else {
        [enc setComputePipelineState:g_p_moe_dn_ext];
    }
    [enc setBuffer:m.bufMoeAct offset:0 atIndex:0];
    [enc setBuffer:lb.moeDownW offset:0 atIndex:1];
    [enc setBuffer:(lb.moeDownS ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:3];
    [enc setBuffer:m.bufMoeTopW offset:0 atIndex:4];
    [enc setBuffer:out_buf offset:out_off atIndex:5];
    [enc setBytes:&dn_p length:sizeof(dn_p) atIndex:6];
    if (!dn_legacy) {
        uint32_t has_db = lb.moeDownBias ? 1u : 0u;
        [enc setBuffer:(iq_buf ?: m.dummyBias) offset:0 atIndex:7];
        [enc setBuffer:(lb.moeDownBias ?: m.dummyBias) offset:0 atIndex:8];
        [enc setBytes:&has_db length:sizeof(has_db) atIndex:9];
    }
    uint32_t dn_rows = dn_legacy ? 8u : 4u;
    [enc dispatchThreadgroups:MTLSizeMake((h + dn_rows - 1u) / dn_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void encode_moe_experts_token(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> in_buf,
    NSUInteger in_off,
    id<MTLBuffer> out_buf
) {
    encode_moe_experts_token_at_off(enc, m, lb, in_buf, in_off, out_buf, 0u);
}

static inline void encode_add_router_linear_bias(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> logits_buf,
    uint32_t num_experts,
    uint32_t batch_size
) {
    if (!lb.moeRouterLinearBias || !g_p_add_bias_rows_f32 || num_experts == 0u || batch_size == 0u) return;
    uint32_t total = batch_size * num_experts;
    [enc setComputePipelineState:g_p_add_bias_rows_f32];
    [enc setBuffer:logits_buf offset:0 atIndex:0];
    [enc setBuffer:lb.moeRouterLinearBias offset:0 atIndex:1];
    [enc setBytes:&num_experts length:sizeof(num_experts) atIndex:2];
    [enc setBytes:&total length:sizeof(total) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void encode_sparse_moe_router_dispatch(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> router_in_buf,
    NSUInteger router_in_off
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    C_GemvF16Params rgp = { c.moe_num_experts, h };
    [enc setComputePipelineState:g_p_moe_router_gemv];
    [enc setBuffer:router_in_buf offset:router_in_off atIndex:0];
    [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
    [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
    [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    encode_add_router_linear_bias(enc, lb, m.bufMoeRouterLogits, c.moe_num_experts, 1u);

    uint32_t eff_mode = (c.moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX)
        ? c.moe_mode
        : PRISM_METAL_MOE_SPARSE_SOFTMAX;
    C_SparseRouterP rp = {
        c.moe_num_experts,
        c.moe_top_k,
        eff_mode,
        lb.moeRouterBias ? 1u : 0u,
        (c.attn_flags & 32u) ? 1u : 0u,
        lb.moePerExpertScale ? 1u : 0u
    };
    [enc setComputePipelineState:g_p_sparse_moe_router];
    [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:0];
    [enc setBuffer:(lb.moeRouterBias ?: m.dummyBias) offset:0 atIndex:1];
    [enc setBuffer:(lb.moePerExpertScale ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:3];
    [enc setBuffer:m.bufMoeTopW offset:0 atIndex:4];
    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static inline int encode_ext_moe_lookahead_router_if_enabled(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> router_in_buf,
    uint32_t batch_size
) {
    if (batch_size != 1u || !m.extMoePrefetchAsyncFn || !router_in_buf ||
        !m.bufLookaheadLogits || !m.bufLookaheadTopIdx || !m.bufLookaheadTopW ||
        !g_p_moe_router_gemv || !g_p_sparse_moe_router) {
        return 0;
    }
    uint32_t next_idx = lb.nextExtMoeLayerIdx;
    if (next_idx == UINT32_MAX || next_idx >= m.cfg.num_layers) {
        return 0;
    }
    PrismMetalLayerBuffers* next_lb = m.layers[next_idx];
    if (!next_lb || next_lb.moeExternalTiered == 0u || !next_lb.moeRouterProjF16) {
        return 0;
    }
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    C_GemvF16Params rgp = { c.moe_num_experts, h };
    [enc setComputePipelineState:g_p_moe_router_gemv];
    [enc setBuffer:router_in_buf offset:0 atIndex:0];
    [enc setBuffer:next_lb.moeRouterProjF16 offset:0 atIndex:1];
    [enc setBuffer:m.bufLookaheadLogits offset:0 atIndex:2];
    [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    encode_add_router_linear_bias(enc, next_lb, m.bufLookaheadLogits, c.moe_num_experts, 1u);

    uint32_t eff_mode = (c.moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX)
        ? c.moe_mode
        : PRISM_METAL_MOE_SPARSE_SOFTMAX;
    C_SparseRouterP rp = {
        c.moe_num_experts,
        c.moe_top_k,
        eff_mode,
        next_lb.moeRouterBias ? 1u : 0u,
        (c.attn_flags & 32u) ? 1u : 0u,
        next_lb.moePerExpertScale ? 1u : 0u
    };
    [enc setComputePipelineState:g_p_sparse_moe_router];
    [enc setBuffer:m.bufLookaheadLogits offset:0 atIndex:0];
    [enc setBuffer:(next_lb.moeRouterBias ?: m.dummyBias) offset:0 atIndex:1];
    [enc setBuffer:(next_lb.moePerExpertScale ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:m.bufLookaheadTopIdx offset:0 atIndex:3];
    [enc setBuffer:m.bufLookaheadTopW offset:0 atIndex:4];
    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return 1;
}

static inline void encode_dense_mlp_stage(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> norm_raw,
    id<MTLBuffer> norm_wht,
    id<MTLBuffer> down_dst,
    uint32_t add_res,
    uint32_t batch_size
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    uint32_t l_inter = lb.interDim;
    PrismMetalQuantSpec sg = lb.slotQuants.slots[SLOT_GATE];
    PrismMetalQuantSpec su = lb.slotQuants.slots[SLOT_UP];
    PrismMetalQuantSpec sd = lb.slotQuants.slots[SLOT_DOWN];
    uint32_t down_wht = prism_quant_spec_uses_wht(sd) ? adaptive_wht_block(l_inter, wht) : 1u;

    uint32_t eff_act = effective_mlp_act_kind(c);
    if (lb.gateUpFused && m.bufGateUp) {
        id<MTLBuffer> gu_in = prism_quant_spec_uses_wht(lb.gateUpFusedQuant) ? norm_wht : norm_raw;
        encode_gemm_quant_batch_spec_off(
            enc, m, gu_in, 0u, lb.gateUpW, lb.gateUpS, nil, m.bufGateUp, 0u,
            2u * l_inter, h, c.group_size, lb.gateUpFusedQuant, 0u, batch_size);
        encode_act_mul_wht_dispatch(
            enc, m.bufGateUp, m.bufGateUp, 0u, m.bufAct,
            l_inter, batch_size, down_wht, eff_act, c.swiglu_limit, 1);
    } else {
        id<MTLBuffer> g_in = prism_quant_spec_uses_wht(sg) ? norm_wht : norm_raw;
        id<MTLBuffer> u_in = prism_quant_spec_uses_wht(su) ? norm_wht : norm_raw;
        encode_gemm_quant_batch_spec_off(
            enc, m, g_in, 0u, lb.gateW, lb.gateS, nil, m.bufGate, 0u,
            l_inter, h, c.group_size, sg, 0u, batch_size);
        encode_gemm_quant_batch_spec_off(
            enc, m, u_in, 0u, lb.upW, lb.upS, nil, m.bufUp, 0u,
            l_inter, h, c.group_size, su, 0u, batch_size);
        encode_act_mul_wht_dispatch(
            enc, m.bufGate, m.bufUp, 0u, m.bufAct,
            l_inter, batch_size, down_wht, eff_act, c.swiglu_limit, 0);
    }
    encode_gemm_quant_batch_spec_off(
        enc, m, m.bufAct, 0u, lb.downW, lb.downS, nil, down_dst, 0u,
        h, l_inter, c.group_size, sd, add_res, batch_size);
}

static inline int exec_external_tiered_moe_with_overlap(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t layer_idx,
    id<MTLBuffer> moe_gu_in,
    id<MTLBuffer> out_buf,
    uint32_t eff_act,
    uint32_t batch_size,
    int has_dense,
    id<MTLBuffer> dense_norm_raw,
    id<MTLBuffer> dense_norm_wht,
    id<MTLBuffer> dense_out_buf,
    int has_lookahead
) {
    if (!io_cmd || !io_enc || !*io_cmd || !*io_enc || !m || !lb) return -1;
    if (!m.hasExtTieredMoe || !m.extPoolBuf || !m.extMoeState || m.extPoolNumSlots == 0u || !m.extMoeFetchFn ||
        !g_p_moe_ext_gate_up_ggml || !g_p_moe_ext_down_reduce_ggml) {
        [*io_enc endEncoding];
        *io_enc = nil;
        *io_cmd = nil;
        return -1;
    }
    PrismMetalModelConfig c = m.cfg;
    if (c.hidden_size == 0u || c.moe_inter_dim == 0u || c.moe_top_k == 0u || c.moe_num_experts == 0u ||
        batch_size == 0u || m.extPoolNumSlots < c.moe_top_k) {
        [*io_enc endEncoding];
        *io_enc = nil;
        *io_cmd = nil;
        return -1;
    }

    id<MTLCommandBuffer> cmd_router = *io_cmd;
    id<MTLCommandQueue> q = [cmd_router commandQueue];
    [*io_enc endEncoding];
    *io_enc = nil;
    *io_cmd = nil;
    [cmd_router commit];

    id<MTLCommandBuffer> cmd_shared = nil;
    if (has_dense && q && dense_norm_raw && dense_norm_wht && dense_out_buf) {
        cmd_shared = [q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc_s = cmd_shared ? [cmd_shared computeCommandEncoder] : nil;
        if (!cmd_shared || !enc_s) {
            [cmd_router waitUntilCompleted];
            return -1;
        }
        encode_dense_mlp_stage(enc_s, m, lb, dense_norm_raw, dense_norm_wht, dense_out_buf, 0u, batch_size);
        [enc_s endEncoding];
        if (m.encodeError) {
            [cmd_router waitUntilCompleted];
            return -1;
        }
        [cmd_shared commit];
    }

    return exec_external_tiered_moe_after_router(
        cmd_router, cmd_shared, io_cmd, io_enc, m, lb, layer_idx,
        moe_gu_in, out_buf, eff_act, batch_size, has_lookahead);
}

static inline void encode_ple_post_mlp_stage(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t layer_idx,
    uint32_t batch_size,
    id<MTLBuffer> ple_ctx_buf,
    id<MTLBuffer> ple_gate_buf,
    id<MTLBuffer> ple_act_buf,
    id<MTLBuffer> next_norm_w,
    int next_need_raw,
    int next_need_wht,
    uint32_t next_max_wht,
    id<MTLBuffer> __strong * out_next_raw,
    id<MTLBuffer> __strong * out_next_wht,
    int* out_next_pre_normed
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    uint32_t pd = c.ple_dim;
    uint32_t total_ple = c.num_layers * pd;
    PrismMetalQuantSpec pgate_q = prism_decode_ple_quant_spec(lb.pleGateW4);
    PrismMetalQuantSpec pproj_q = prism_decode_ple_quant_spec(lb.pleProjW4);
    id<MTLBuffer> pg_in = m.bufX;
    if (prism_quant_spec_uses_wht(pgate_q)) {
        encode_copy_wht_batch(enc, m.bufX, m.bufNorm, h, batch_size, wht);
        pg_in = m.bufNorm;
    }
    encode_gemm_quant_batch_spec_off(
        enc, m, pg_in, 0u, lb.pleGateW, lb.pleGateS, nil, ple_gate_buf, 0u,
        pd, h, c.group_size, pgate_q, 0u, batch_size);
    uint32_t p_wht = prism_quant_spec_uses_wht(pproj_q) ? adaptive_wht_block(pd, wht) : 1u;
    size_t ctx_base_off = (size_t)layer_idx * pd * sizeof(float);
    C_ActWhtParams psp = { pd, p_wht, c.act_kind, 0u, c.swiglu_limit, pd, total_ple, pd };
    [enc setComputePipelineState:g_p_act_wht];
    [enc setBuffer:ple_gate_buf offset:0 atIndex:0];
    [enc setBuffer:ple_ctx_buf offset:ctx_base_off atIndex:1];
    [enc setBuffer:ple_act_buf offset:0 atIndex:2];
    [enc setBytes:&psp length:sizeof(psp) atIndex:3];
    if (p_wht > 1u && (pd % p_wht) == 0u) {
        [enc dispatchThreadgroups:MTLSizeMake(pd / p_wht, batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(p_wht >= 64u ? 64u : 32u, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((pd + 127u) / 128u, batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    encode_gemm_quant_batch_spec_off(
        enc, m, ple_act_buf, 0u, lb.pleProjW, lb.pleProjS, nil, m.bufNorm, 0u,
        h, pd, c.group_size, pproj_q, 0u, batch_size);
    if (next_norm_w && out_next_pre_normed &&
        encode_rmsnorm_add_and_next_norm_dual(
            enc, m, m.bufNorm, lb.plePostNorm, m.bufX, next_norm_w,
            h, c.rms_norm_eps, lb.layerScalar, 1u, next_max_wht, batch_size,
            next_need_raw, next_need_wht, out_next_raw, out_next_wht)) {
        *out_next_pre_normed = 1;
    } else {
        C_NormAddParams nap_ple = { h, c.rms_norm_eps, lb.layerScalar, 1u };
        [enc setComputePipelineState:g_p_rmsnorm_add];
        [enc setBuffer:m.bufNorm offset:0 atIndex:0];
        [enc setBuffer:lb.plePostNorm offset:0 atIndex:1];
        [enc setBuffer:m.bufX offset:0 atIndex:2];
        [enc setBytes:&nap_ple length:sizeof(nap_ple) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static inline void encode_moe_post_combine_batch_ex(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> norm_raw,
    int has_dense,
    uint32_t batch_size,
    float eff_layer_scalar
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    if (has_dense) {
        if (lb.q4SharedGateF16) {
            if (batch_size == 1u) {
                [enc setComputePipelineState:g_p_gated_shared_add];
            } else {
                [enc setComputePipelineState:g_p_gated_shared_add_batch];
            }
            [enc setBuffer:norm_raw offset:0 atIndex:0];
            [enc setBuffer:lb.q4SharedGateF16 offset:0 atIndex:1];
            [enc setBuffer:m.bufMoeH1 offset:0 atIndex:2];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:3];
            [enc setBytes:&h length:sizeof(h) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_vec_add_f32(enc, m.bufMoeOut, 0u, m.bufMoeH1, 0u, batch_size * h);
        }
    }
    if (lb.mlpPostNorm) {
        C_NormAddParams nap = { h, c.rms_norm_eps, eff_layer_scalar, 1u };
        [enc setComputePipelineState:g_p_rmsnorm_add];
        [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
        [enc setBuffer:lb.mlpPostNorm offset:0 atIndex:1];
        [enc setBuffer:m.bufX offset:0 atIndex:2];
        [enc setBytes:&nap length:sizeof(nap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        encode_vec_add_f32(enc, m.bufX, 0u, m.bufMoeOut, 0u, batch_size * h);
        if (eff_layer_scalar != 1.0f) {
            C_NormAddParams nap = { h, c.rms_norm_eps, eff_layer_scalar, 0u };
            [enc setComputePipelineState:g_p_rmsnorm_add];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:m.dummyBias offset:0 atIndex:1];
            [enc setBuffer:m.bufX offset:0 atIndex:2];
            [enc setBytes:&nap length:sizeof(nap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
}

static inline void encode_moe_post_combine_batch(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> norm_raw,
    int has_dense,
    uint32_t batch_size
) {
    encode_moe_post_combine_batch_ex(enc, m, lb, norm_raw, has_dense, batch_size, lb.layerScalar);
}

static inline void layer_mlp_norm_flags(
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    int* out_need_raw,
    int* out_need_wht
) {
    PrismMetalModelConfig c = m.cfg;
    int has_dense = (lb.moeHasDenseMlp != 0u);
    int has_moe = (c.moe_num_experts > 0u && (lb.moeGateUpW != nil || lb.moeExternalTiered != 0u));
    int is_gemma4_moe = has_moe && (c.moe_mode == PRISM_METAL_MOE_GEMMA4_PARALLEL
        || (c.moe_mode == PRISM_METAL_MOE_NONE && c.qwen4_hc_count == 0u));
    int need_raw = 0, need_wht = 0;
    if (has_dense) {
        int gw = prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_GATE]);
        int uw = prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_UP]);
        need_wht |= (gw || uw);
        need_raw |= (!gw || !uw);
    }
    if (has_moe && !is_gemma4_moe) {
        need_raw = 1;
        need_wht |= prism_quant_spec_uses_wht(lb.moeGuQuant);
    }
    *out_need_raw = need_raw;
    *out_need_wht = need_wht;
}

static inline int encode_layer_mlp_and_moe_ex(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t layer_idx,
    uint32_t batch_size,
    int do_ple,
    id<MTLBuffer> ple_ctx_buf,
    id<MTLBuffer> ple_gate_buf,
    id<MTLBuffer> ple_act_buf,
    int pre_normed,
    id<MTLBuffer> pre_norm_raw,
    id<MTLBuffer> pre_norm_wht,
    id<MTLBuffer> next_norm_w,
    int next_need_raw,
    int next_need_wht,
    uint32_t next_max_wht,
    id<MTLBuffer> __strong * out_next_raw,
    id<MTLBuffer> __strong * out_next_wht,
    int* out_next_pre_normed
) {
    if (out_next_pre_normed) *out_next_pre_normed = 0;
    id<MTLComputeCommandEncoder> enc = *io_enc;
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    size_t h_bytes = (size_t)h * sizeof(float);
    int has_dense = (lb.moeHasDenseMlp != 0u);
    int has_moe = (c.moe_num_experts > 0u && (lb.moeGateUpW != nil || lb.moeExternalTiered != 0u));
    int is_gemma4_moe = has_moe && (c.moe_mode == PRISM_METAL_MOE_GEMMA4_PARALLEL
        || (c.moe_mode == PRISM_METAL_MOE_NONE && c.qwen4_hc_count == 0u));

    id<MTLBuffer> norm_raw = pre_normed ? pre_norm_raw : m.bufNorm;
    id<MTLBuffer> norm_wht = pre_normed ? pre_norm_wht : m.bufNorm;
    if (!pre_normed) {
        int need_raw = 0, need_wht = 0;
        layer_mlp_norm_flags(m, lb, &need_raw, &need_wht);
        prepare_norm_dual(
            enc, m, m.bufX, lb.postAttnNorm, h, c.rms_norm_eps, wht, batch_size,
            need_raw, need_wht, &norm_raw, &norm_wht);
    }

    int has_phase2c_bias = (lb.moeRouterLinearBias != nil || lb.moeGateBias != nil ||
        lb.moeUpBias != nil || lb.moeDownBias != nil);
    int can_grouped_moe = has_moe && (lb.moeExternalTiered == 0u) && !has_phase2c_bias &&
        can_encode_grouped_moe(m, lb, batch_size, has_dense, is_gemma4_moe);
    uint32_t eff_act = effective_mlp_act_kind(c);
    int has_ple_stage = (do_ple && lb.pleGateW && lb.pleProjW && lb.plePostNorm &&
                         ple_ctx_buf && ple_gate_buf && ple_act_buf);

    if (is_gemma4_moe) {
        if (has_dense) {
            encode_dense_mlp_stage(enc, m, lb, norm_raw, norm_wht, m.bufMoeH1, 0u, batch_size);
        }
        if (can_grouped_moe) {
            float saved_scalar = lb.layerScalar;
            if (has_ple_stage) lb.layerScalar = 1.0f;
            encode_gemma4_moe_batched(io_cmd, io_enc, m, lb, eff_act, batch_size);
            lb.layerScalar = saved_scalar;
            enc = *io_enc;
            if (has_ple_stage) {
                encode_ple_post_mlp_stage(
                    enc, m, lb, layer_idx, batch_size, ple_ctx_buf, ple_gate_buf, ple_act_buf,
                    next_norm_w, next_need_raw, next_need_wht, next_max_wht,
                    out_next_raw, out_next_wht, out_next_pre_normed);
            }
            return 0;
        }
        float combine_scalar = has_ple_stage ? 1.0f : lb.layerScalar;
        for (uint32_t b = 0u; b < batch_size; ++b) {
            size_t tok_off = (size_t)b * h_bytes;
            C_G4RouterP rp_m = { h, c.moe_num_experts, c.moe_top_k, c.rms_norm_eps };
            [enc setComputePipelineState:g_p_gemma4_router_prep];
            [enc setBuffer:m.bufX offset:tok_off atIndex:0];
            [enc setBuffer:lb.moeRouterScale offset:0 atIndex:1];
            [enc setBuffer:m.bufMoeRouterIn offset:0 atIndex:2];
            [enc setBytes:&rp_m length:sizeof(rp_m) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            C_GemvF16Params rgp = { c.moe_num_experts, h };
            [enc setComputePipelineState:g_p_moe_router_gemv];
            [enc setBuffer:m.bufMoeRouterIn offset:0 atIndex:0];
            [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
            [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
            [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:g_p_gemma4_router];
            [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:0];
            [enc setBuffer:lb.moePerExpertScale offset:0 atIndex:1];
            [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:2];
            [enc setBuffer:m.bufMoeTopW offset:0 atIndex:3];
            [enc setBytes:&rp_m length:sizeof(rp_m) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            uint32_t m_wht = prism_quant_spec_uses_wht(lb.moeGuQuant) ? adaptive_wht_block(h, wht) : 1u;
            C_NormParams np_m2 = { h, c.rms_norm_eps, m_wht, 0u };
            [enc setComputePipelineState:g_p_rmsnorm];
            [enc setBuffer:m.bufX offset:tok_off atIndex:0];
            [enc setBuffer:lb.moePreNorm2 offset:0 atIndex:1];
            [enc setBuffer:m.bufNorm offset:0 atIndex:2];
            [enc setBytes:&np_m2 length:sizeof(np_m2) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_moe_experts_token(enc, m, lb, m.bufNorm, 0u, m.bufMoeOut);

            C_NormAddParams nap_f = { h, c.rms_norm_eps, combine_scalar, 1u };
            [enc setComputePipelineState:g_p_moe_combine];
            [enc setBuffer:m.bufMoeH1 offset:tok_off atIndex:0];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:1];
            [enc setBuffer:lb.moePostNorm1 offset:0 atIndex:2];
            [enc setBuffer:lb.moePostNorm2 offset:0 atIndex:3];
            [enc setBuffer:lb.mlpPostNorm offset:0 atIndex:4];
            [enc setBuffer:m.bufX offset:tok_off atIndex:5];
            [enc setBytes:&nap_f length:sizeof(nap_f) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (has_ple_stage) {
            encode_ple_post_mlp_stage(
                enc, m, lb, layer_idx, batch_size, ple_ctx_buf, ple_gate_buf, ple_act_buf,
                next_norm_w, next_need_raw, next_need_wht, next_max_wht,
                out_next_raw, out_next_wht, out_next_pre_normed);
        }
        return 0;
    }

    if (has_moe) {
        id<MTLBuffer> moe_gu_in = prism_quant_spec_uses_wht(lb.moeGuQuant) ? norm_wht : norm_raw;
        float combine_scalar = has_ple_stage ? 1.0f : lb.layerScalar;
        if (lb.moeExternalTiered != 0u) {
            if (!prism_ext_moe_ensure_batch_buffers_locked(m, batch_size)) {
                if (*io_enc) { [*io_enc endEncoding]; *io_enc = nil; }
                *io_cmd = nil;
                return -1;
            }
            if (batch_size == 1u) {
                encode_sparse_moe_router_dispatch(enc, m, lb, norm_raw, 0u);
            } else {
                if (!g_p_moe_router_gemm_f16 || !g_p_sparse_moe_router_batch) {
                    if (*io_enc) { [*io_enc endEncoding]; *io_enc = nil; }
                    *io_cmd = nil;
                    return -1;
                }
                C_MoeRouterGemmP rgp = { c.moe_num_experts, h, batch_size, 0u };
                [enc setComputePipelineState:g_p_moe_router_gemm_f16];
                [enc setBuffer:norm_raw offset:0 atIndex:0];
                [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
                [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
                [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, (batch_size + 7u) / 8u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                encode_add_router_linear_bias(enc, lb, m.bufMoeRouterLogits, c.moe_num_experts, batch_size);
                uint32_t eff_mode = (c.moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX)
                    ? c.moe_mode
                    : PRISM_METAL_MOE_SPARSE_SOFTMAX;
                C_SparseRouterP rp = {
                    c.moe_num_experts,
                    c.moe_top_k,
                    eff_mode,
                    lb.moeRouterBias ? 1u : 0u,
                    (c.attn_flags & 32u) ? 1u : 0u,
                    lb.moePerExpertScale ? 1u : 0u
                };
                [enc setComputePipelineState:g_p_sparse_moe_router_batch];
                [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:0];
                [enc setBuffer:(lb.moeRouterBias ?: m.dummyBias) offset:0 atIndex:1];
                [enc setBuffer:(lb.moePerExpertScale ?: m.dummyBias) offset:0 atIndex:2];
                [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:3];
                [enc setBuffer:m.bufMoeTopW offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            int has_la = encode_ext_moe_lookahead_router_if_enabled(enc, m, lb, norm_raw, batch_size);
            if (exec_external_tiered_moe_with_overlap(
                    io_cmd, io_enc, m, lb, layer_idx, moe_gu_in, m.bufMoeOut, eff_act, batch_size,
                    has_dense, norm_raw, norm_wht, m.bufMoeH1, has_la) != 0) {
                return -1;
            }
            enc = *io_enc;
            encode_moe_post_combine_batch_ex(enc, m, lb, norm_raw, has_dense, batch_size, combine_scalar);
            if (has_ple_stage) {
                encode_ple_post_mlp_stage(
                    enc, m, lb, layer_idx, batch_size, ple_ctx_buf, ple_gate_buf, ple_act_buf,
                    next_norm_w, next_need_raw, next_need_wht, next_max_wht,
                    out_next_raw, out_next_wht, out_next_pre_normed);
            }
            return 0;
        }
        if (has_dense) {
            encode_dense_mlp_stage(enc, m, lb, norm_raw, norm_wht, m.bufMoeH1, 0u, batch_size);
        }
        if (can_grouped_moe) {
            float saved_scalar = lb.layerScalar;
            if (has_ple_stage) lb.layerScalar = 1.0f;
            encode_sparse_moe_batched(io_cmd, io_enc, m, lb, norm_raw, moe_gu_in, eff_act, has_dense, batch_size);
            lb.layerScalar = saved_scalar;
            enc = *io_enc;
            if (has_ple_stage) {
                encode_ple_post_mlp_stage(
                    enc, m, lb, layer_idx, batch_size, ple_ctx_buf, ple_gate_buf, ple_act_buf,
                    next_norm_w, next_need_raw, next_need_wht, next_max_wht,
                    out_next_raw, out_next_wht, out_next_pre_normed);
            }
            return 0;
        }
        for (uint32_t b = 0u; b < batch_size; ++b) {
            size_t tok_off = (size_t)b * h_bytes;
            encode_sparse_moe_router_dispatch(enc, m, lb, norm_raw, tok_off);
            encode_moe_experts_token(enc, m, lb, moe_gu_in, tok_off, m.bufMoeOut);
            if (has_dense) {
                if (lb.q4SharedGateF16) {
                    [enc setComputePipelineState:g_p_gated_shared_add];
                    [enc setBuffer:norm_raw offset:tok_off atIndex:0];
                    [enc setBuffer:lb.q4SharedGateF16 offset:0 atIndex:1];
                    [enc setBuffer:m.bufMoeH1 offset:tok_off atIndex:2];
                    [enc setBuffer:m.bufMoeOut offset:0u atIndex:3];
                    [enc setBytes:&h length:sizeof(h) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    encode_vec_add_f32(enc, m.bufMoeOut, 0u, m.bufMoeH1, tok_off, h);
                }
            }
            if (lb.mlpPostNorm) {
                C_NormAddParams nap = { h, c.rms_norm_eps, combine_scalar, 1u };
                [enc setComputePipelineState:g_p_rmsnorm_add];
                [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
                [enc setBuffer:lb.mlpPostNorm offset:0 atIndex:1];
                [enc setBuffer:m.bufX offset:tok_off atIndex:2];
                [enc setBytes:&nap length:sizeof(nap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_vec_add_f32(enc, m.bufX, tok_off, m.bufMoeOut, 0u, h);
            }
        }
        if (!lb.mlpPostNorm && combine_scalar != 1.0f) {
            C_NormAddParams nap = { h, c.rms_norm_eps, combine_scalar, 0u };
            [enc setComputePipelineState:g_p_rmsnorm_add];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:m.dummyBias offset:0 atIndex:1];
            [enc setBuffer:m.bufX offset:0 atIndex:2];
            [enc setBytes:&nap length:sizeof(nap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (has_ple_stage) {
            encode_ple_post_mlp_stage(
                enc, m, lb, layer_idx, batch_size, ple_ctx_buf, ple_gate_buf, ple_act_buf,
                next_norm_w, next_need_raw, next_need_wht, next_max_wht,
                out_next_raw, out_next_wht, out_next_pre_normed);
        }
        return 0;
    }

    if (lb.mlpPostNorm) {
        encode_dense_mlp_stage(enc, m, lb, norm_raw, norm_wht, m.bufNorm, 0u, batch_size);
        if (!has_ple_stage) {
            if (next_norm_w && out_next_pre_normed &&
                encode_rmsnorm_add_and_next_norm_dual(
                    enc, m, m.bufNorm, lb.mlpPostNorm, m.bufX, next_norm_w,
                    h, c.rms_norm_eps, lb.layerScalar, 1u, next_max_wht, batch_size,
                    next_need_raw, next_need_wht, out_next_raw, out_next_wht)) {
                *out_next_pre_normed = 1;
            } else {
                C_NormAddParams nap = { h, c.rms_norm_eps, lb.layerScalar, 1u };
                [enc setComputePipelineState:g_p_rmsnorm_add];
                [enc setBuffer:m.bufNorm offset:0 atIndex:0];
                [enc setBuffer:lb.mlpPostNorm offset:0 atIndex:1];
                [enc setBuffer:m.bufX offset:0 atIndex:2];
                [enc setBytes:&nap length:sizeof(nap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return 0;
        }
        C_NormAddParams nap = { h, c.rms_norm_eps, 1.0f, 1u };
        [enc setComputePipelineState:g_p_rmsnorm_add];
        [enc setBuffer:m.bufNorm offset:0 atIndex:0];
        [enc setBuffer:lb.mlpPostNorm offset:0 atIndex:1];
        [enc setBuffer:m.bufX offset:0 atIndex:2];
        [enc setBytes:&nap length:sizeof(nap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_ple_post_mlp_stage(
            enc, m, lb, layer_idx, batch_size, ple_ctx_buf, ple_gate_buf, ple_act_buf,
            next_norm_w, next_need_raw, next_need_wht, next_max_wht,
            out_next_raw, out_next_wht, out_next_pre_normed);
        return 0;
    }

    encode_dense_mlp_stage(enc, m, lb, norm_raw, norm_wht, m.bufX, 1u, batch_size);
    if (has_ple_stage) {
        encode_ple_post_mlp_stage(
            enc, m, lb, layer_idx, batch_size, ple_ctx_buf, ple_gate_buf, ple_act_buf,
            next_norm_w, next_need_raw, next_need_wht, next_max_wht,
            out_next_raw, out_next_wht, out_next_pre_normed);
    } else if (lb.layerScalar != 1.0f) {
        if (next_norm_w && out_next_pre_normed &&
            encode_rmsnorm_add_and_next_norm_dual(
                enc, m, m.bufX, nil, m.bufX, next_norm_w,
                h, c.rms_norm_eps, lb.layerScalar, 0u, next_max_wht, batch_size,
                next_need_raw, next_need_wht, out_next_raw, out_next_wht)) {
            *out_next_pre_normed = 1;
        } else {
            C_NormAddParams nap = { h, c.rms_norm_eps, lb.layerScalar, 0u };
            [enc setComputePipelineState:g_p_rmsnorm_add];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:m.dummyBias offset:0 atIndex:1];
            [enc setBuffer:m.bufX offset:0 atIndex:2];
            [enc setBytes:&nap length:sizeof(nap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    return 0;
}

static inline int encode_layer_mlp_and_moe(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t layer_idx,
    uint32_t batch_size,
    int do_ple,
    id<MTLBuffer> ple_ctx_buf,
    id<MTLBuffer> ple_gate_buf,
    id<MTLBuffer> ple_act_buf
) {
    return encode_layer_mlp_and_moe_ex(
        io_cmd, io_enc, m, lb, layer_idx, batch_size,
        do_ple, ple_ctx_buf, ple_gate_buf, ple_act_buf,
        0, nil, nil, nil, 0, 0, 1u, NULL, NULL, NULL);
}

#endif /* PRISM_HAL_METAL_RUNTIME_MOE_H */
