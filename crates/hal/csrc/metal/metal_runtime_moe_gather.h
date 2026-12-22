#ifndef PRISM_HAL_METAL_RUNTIME_MOE_GATHER_H
#define PRISM_HAL_METAL_RUNTIME_MOE_GATHER_H

#import "metal_runtime_ext.h"

static inline int prism_moe_quant_supports_gather(PrismMetalQuantSpec spec) {
    if (spec.mode == PRISM_METAL_QUANT_W8 || spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) {
        return 1;
    }
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        uint32_t gt = spec.ggml_type;
        return (gt == 0u || gt == 1u || gt == 30u || gt == 2u || gt == 3u ||
                gt == 6u || gt == 7u || gt == 8u || gt == 10u || gt == 11u ||
                gt == 12u || gt == 13u || gt == 14u || gt == 20u || gt == 23u ||
                gt == 34u || gt == 35u || gt == 39u ||
                (gt >= 16u && gt <= 19u) || gt == 21u || gt == 22u || gt == 29u);
    }
    return 0;
}

static inline int prism_moe_ggml_dim_aligned(PrismMetalQuantSpec spec, uint32_t in_dim) {
    if (spec.mode != PRISM_METAL_QUANT_GGML) return 1;
    uint32_t gt = spec.ggml_type;
    if (gt == 0u || gt == 1u || gt == 30u) return in_dim > 0u;
    if (gt == 2u || gt == 3u || gt == 6u || gt == 7u || gt == 8u || gt == 20u || gt == 39u) {
        return in_dim > 0u && (in_dim & 31u) == 0u;
    }
    return in_dim > 0u && (in_dim & 255u) == 0u;
}

static inline int ensure_moe_batch_buffers_locked(PrismMetalGraphModel* m, uint32_t batch_size) {
    if (batch_size < 8u || m.cfg.moe_num_experts == 0u) return 0;
    if (m.moeBatchCap >= batch_size && m.bufMoeExpertOffsets && m.bufMoeSortedPairs &&
        m.bufMoeTileInfo && m.bufMoeIndirect && m.bufMoeTopIdx && m.bufMoeTopW &&
        m.bufMoeAct && m.bufMoeOut && m.bufMoeRouterIn && m.bufMoeRouterLogits &&
        (!m.bufMoeH1 || [m.bufMoeH1 length] >= (size_t)batch_size * (size_t)m.cfg.hidden_size * sizeof(float))) {
        return 1;
    }
    uint32_t new_cap = (batch_size <= 64u) ? 64u : ((batch_size <= 512u) ? 512u : batch_size);
    if (m.moeBatchCap > new_cap) new_cap = m.moeBatchCap;
    size_t h = m.cfg.hidden_size;
    size_t tk = (m.cfg.moe_top_k > 0u) ? m.cfg.moe_top_k : 1u;
    size_t mi = m.cfg.moe_inter_dim;
    size_t ne = m.cfg.moe_num_experts;
    size_t pairs = (size_t)new_cap * tk;

    id<MTLBuffer> bTopIdx = [g_dev newBufferWithLength:pairs * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTopW = [g_dev newBufferWithLength:pairs * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bAct = [g_dev newBufferWithLength:pairs * mi * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOut = [g_dev newBufferWithLength:(size_t)new_cap * h * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bRIn = [g_dev newBufferWithLength:(size_t)new_cap * h * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bRLog = [g_dev newBufferWithLength:(size_t)new_cap * ne * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOff = m.bufMoeExpertOffsets ?: [g_dev newBufferWithLength:(ne + 1u) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPairs = [g_dev newBufferWithLength:pairs * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTiles = [g_dev newBufferWithLength:(pairs + ne) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bInd = m.bufMoeIndirect ?: [g_dev newBufferWithLength:2u * sizeof(MTLDispatchThreadgroupsIndirectArguments) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bH1 = m.bufMoeH1;
    if (!bH1 || [bH1 length] < (size_t)new_cap * h * sizeof(float)) {
        bH1 = [g_dev newBufferWithLength:(size_t)new_cap * h * sizeof(float) options:MTLResourceStorageModeShared];
    }
    if (!bTopIdx || !bTopW || !bAct || !bOut || !bRIn || !bRLog ||
        !bOff || !bPairs || !bTiles || !bInd || !bH1) {
        return 0;
    }
    m.bufMoeTopIdx = bTopIdx;
    m.bufMoeTopW = bTopW;
    m.bufMoeAct = bAct;
    m.bufMoeOut = bOut;
    m.bufMoeRouterIn = bRIn;
    m.bufMoeRouterLogits = bRLog;
    m.bufMoeExpertOffsets = bOff;
    m.bufMoeSortedPairs = bPairs;
    m.bufMoeTileInfo = bTiles;
    m.bufMoeIndirect = bInd;
    m.bufMoeH1 = bH1;
    m.moeBatchCap = new_cap;
    return 1;
}

static inline size_t prism_moe_gather_row_bytes(PrismMetalQuantSpec spec, uint32_t in_dim) {
    if (spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) return (size_t)((in_dim + 1u) >> 1);
    if (spec.mode == PRISM_METAL_QUANT_W8) return (size_t)in_dim;
    if (spec.mode != PRISM_METAL_QUANT_GGML) return 0u;
    switch (spec.ggml_type) {
        case 0u:  return (size_t)in_dim * 4u;
        case 1u:
        case 30u: return (size_t)in_dim * 2u;
        case 2u:
        case 20u: return ((in_dim & 31u) == 0u) ? ((size_t)(in_dim >> 5) * 18u) : 0u;
        case 3u:  return ((in_dim & 31u) == 0u) ? ((size_t)(in_dim >> 5) * 20u) : 0u;
        case 6u:  return ((in_dim & 31u) == 0u) ? ((size_t)(in_dim >> 5) * 22u) : 0u;
        case 7u:  return ((in_dim & 31u) == 0u) ? ((size_t)(in_dim >> 5) * 24u) : 0u;
        case 8u:  return ((in_dim & 31u) == 0u) ? ((size_t)(in_dim >> 5) * 34u) : 0u;
        case 10u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 84u) : 0u;
        case 11u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 110u) : 0u;
        case 12u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 144u) : 0u;
        case 13u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 176u) : 0u;
        case 14u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 210u) : 0u;
        case 16u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 66u) : 0u;
        case 17u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 74u) : 0u;
        case 18u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 98u) : 0u;
        case 19u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 50u) : 0u;
        case 21u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 110u) : 0u;
        case 22u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 82u) : 0u;
        case 23u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 136u) : 0u;
        case 29u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 56u) : 0u;
        case 34u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 54u) : 0u;
        case 35u: return ((in_dim & 255u) == 0u) ? ((size_t)(in_dim >> 8) * 66u) : 0u;
        case 39u: return ((in_dim & 31u) == 0u) ? ((size_t)(in_dim >> 5) * 17u) : 0u;
        default:  return 0u;
    }
}

static inline int can_encode_grouped_moe(
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t batch_size,
    int has_dense,
    int is_gemma4_moe
) {
    uint32_t ne = m.cfg.moe_num_experts;
    uint32_t tk = m.cfg.moe_top_k;
    if (batch_size < 8u || ne == 0u || ne > 65535u || tk == 0u || tk > 256u ||
        (uint64_t)batch_size * (uint64_t)tk > 65535ull) {
        return 0;
    }
    if (!is_gemma4_moe && ne > 1024u) {
        return 0;
    }
    if (!g_p_moe_bucket_sort || !g_p_moe_gather_gu ||
        !g_p_moe_gather_dn_scatter || !g_p_moe_zero_f32 || !g_p_moe_router_gemm_f16) {
        return 0;
    }
    if (lb.moeExternalTiered != 0u || !lb.moeGateUpW || !lb.moeDownW) {
        return 0;
    }
    if (lb.moeSplitGateUp != 0u && lb.moeInterleavedGateUp != 0u) {
        return 0;
    }
    if (lb.moeGateBias != nil || lb.moeUpBias != nil || lb.moeDownBias != nil) {
        return 0;
    }
    if (!prism_moe_quant_supports_gather(lb.moeGuQuant) ||
        !prism_moe_quant_supports_gather(lb.moeDnQuant) ||
        !prism_moe_ggml_dim_aligned(lb.moeGuQuant, m.cfg.hidden_size) ||
        !prism_moe_ggml_dim_aligned(lb.moeDnQuant, m.cfg.moe_inter_dim)) {
        return 0;
    }
    if (lb.moeSplitGateUp != 0u) {
        PrismMetalQuantSpec up_q = lb.moeUpQuant;
        if (up_q.mode != lb.moeGuQuant.mode) {
            return 0;
        }
        if (!prism_moe_quant_supports_gather(up_q) ||
            !prism_moe_ggml_dim_aligned(up_q, m.cfg.hidden_size)) {
            return 0;
        }
        if (prism_ggml_type_needs_iq_table(up_q) && !m.iqTableBuf && !g_iq_table_buf) {
            return 0;
        }
        size_t g_rb = prism_moe_gather_row_bytes(lb.moeGuQuant, m.cfg.hidden_size);
        size_t u_rb = prism_moe_gather_row_bytes(up_q, m.cfg.hidden_size);
        size_t e_mi = (size_t)ne * (size_t)m.cfg.moe_inter_dim;
        if (g_rb == 0u || u_rb == 0u || [lb.moeGateUpW length] < e_mi * (g_rb + u_rb)) {
            return 0;
        }
    }
    if ((prism_ggml_type_needs_iq_table(lb.moeGuQuant) || prism_ggml_type_needs_iq_table(lb.moeDnQuant)) &&
        !m.iqTableBuf && !g_iq_table_buf) {
        return 0;
    }
    if (is_gemma4_moe) {
        if (!g_p_gemma4_router_prep_batch || !g_p_gemma4_router_batch || !g_p_moe_combine_batch) {
            return 0;
        }
    } else {
        if (!g_p_sparse_moe_router_batch ||
            (has_dense && lb.q4SharedGateF16 && !g_p_gated_shared_add_batch)) {
            return 0;
        }
    }
    return ensure_moe_batch_buffers_locked(m, batch_size);
}

static inline void encode_moe_experts_batched(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> in_buf,
    id<MTLBuffer> out_buf,
    uint32_t eff_act,
    uint32_t batch_size
) {
    id<MTLComputeCommandEncoder> enc = *io_enc;
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t mi = c.moe_inter_dim;
    uint32_t tk = c.moe_top_k;
    uint32_t ne = c.moe_num_experts;
    PrismMetalQuantSpec gu = lb.moeGuQuant;
    PrismMetalQuantSpec dn = lb.moeDnQuant;
    id<MTLBuffer> iq_buf = (m.iqTableBuf ?: g_iq_table_buf);

    uint32_t total_pairs = batch_size * tk;
    uint32_t gu_grid_x = (mi + 63u) / 64u;
    uint32_t dn_grid_x = (h + 63u) / 64u;
    C_MoeBucketP bp = { total_pairs, ne, tk, 32u };
    [enc setComputePipelineState:g_p_moe_bucket_sort];
    [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:0];
    [enc setBuffer:m.bufMoeExpertOffsets offset:0 atIndex:1];
    [enc setBuffer:m.bufMoeSortedPairs offset:0 atIndex:2];
    [enc setBuffer:m.bufMoeTileInfo offset:0 atIndex:3];
    [enc setBuffer:m.bufMoeIndirect offset:0 atIndex:4];
    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
    [enc setBytes:&gu_grid_x length:sizeof(gu_grid_x) atIndex:6];
    [enc setBytes:&dn_grid_x length:sizeof(dn_grid_x) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    /* Per Apple Metal spec, indirect dispatch argument buffers written by a compute shader
     * must be synchronized across an encoder boundary so the Command Processor reads fresh args. */
    [enc endEncoding];
    enc = [*io_cmd computeCommandEncoder];
    *io_enc = enc;

    uint32_t g_h = (h + c.group_size - 1u) / c.group_size;
    uint32_t layout_flags = 0u;
    NSUInteger up_w_off = 0u;
    NSUInteger up_s_off = 0u;
    if (lb.moeInterleavedGateUp != 0u) {
        layout_flags |= 1u;
    } else if (lb.moeSplitGateUp != 0u) {
        layout_flags |= 2u;
        if (lb.moeUpQuant.mode == PRISM_METAL_QUANT_GGML &&
            lb.moeUpQuant.ggml_type != gu.ggml_type) {
            layout_flags |= 4u | ((lb.moeUpQuant.ggml_type & 0xFFu) << 8);
        }
        size_t g_rb = prism_moe_gather_row_bytes(gu, h);
        up_w_off = (NSUInteger)((size_t)ne * (size_t)mi * g_rb);
        if (lb.moeGateUpS && gu.mode <= PRISM_METAL_QUANT_W4_HADAMARD_128) {
            up_s_off = (NSUInteger)((size_t)ne * (size_t)mi * (size_t)g_h * sizeof(uint16_t));
        }
    }
    C_MoeGatherP gu_p = {
        mi, h, c.group_size, g_h, tk, eff_act, gu.mode, gu.ggml_type,
        c.swiglu_limit, ne, batch_size, layout_flags
    };
    [enc setComputePipelineState:g_p_moe_gather_gu];
    [enc setBuffer:in_buf offset:0 atIndex:0];
    [enc setBuffer:lb.moeGateUpW offset:0 atIndex:1];
    [enc setBuffer:(lb.moeGateUpS ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:m.bufMoeExpertOffsets offset:0 atIndex:3];
    [enc setBuffer:m.bufMoeSortedPairs offset:0 atIndex:4];
    [enc setBuffer:m.bufMoeTileInfo offset:0 atIndex:5];
    [enc setBuffer:m.bufMoeAct offset:0 atIndex:6];
    [enc setBytes:&gu_p length:sizeof(gu_p) atIndex:7];
    [enc setBuffer:(iq_buf ?: m.dummyBias) offset:0 atIndex:8];
    [enc setBuffer:lb.moeGateUpW offset:up_w_off atIndex:9];
    [enc setBuffer:(lb.moeGateUpS ?: m.dummyBias) offset:up_s_off atIndex:10];
    [enc dispatchThreadgroupsWithIndirectBuffer:m.bufMoeIndirect
        indirectBufferOffset:0
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (prism_quant_spec_uses_wht(dn) && lb.moeDownWht > 1u && (mi % lb.moeDownWht) == 0u) {
        uint32_t total_act = total_pairs * mi;
        uint32_t blk = lb.moeDownWht;
        uint32_t tg = (blk == 128u) ? 32u : (blk >= 64u ? 64u : 32u);
        [enc setComputePipelineState:g_p_wht];
        [enc setBuffer:m.bufMoeAct offset:0 atIndex:0];
        [enc setBytes:&total_act length:sizeof(total_act) atIndex:1];
        [enc setBytes:&blk length:sizeof(blk) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(total_act / blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    uint32_t n_out = batch_size * h;
    [enc setComputePipelineState:g_p_moe_zero_f32];
    [enc setBuffer:out_buf offset:0 atIndex:0];
    [enc setBytes:&n_out length:sizeof(n_out) atIndex:1];
    uint32_t ztg = (n_out < 256u) ? n_out : 256u;
    if (ztg == 0u) ztg = 1u;
    [enc dispatchThreads:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(ztg, 1, 1)];

    uint32_t g_m = (mi + c.group_size - 1u) / c.group_size;
    C_MoeGatherP dn_p = {
        h, mi, c.group_size, g_m, tk, eff_act, dn.mode, dn.ggml_type,
        c.swiglu_limit, ne, batch_size, 0u
    };
    [enc setComputePipelineState:g_p_moe_gather_dn_scatter];
    [enc setBuffer:m.bufMoeAct offset:0 atIndex:0];
    [enc setBuffer:lb.moeDownW offset:0 atIndex:1];
    [enc setBuffer:(lb.moeDownS ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:m.bufMoeExpertOffsets offset:0 atIndex:3];
    [enc setBuffer:m.bufMoeSortedPairs offset:0 atIndex:4];
    [enc setBuffer:m.bufMoeTileInfo offset:0 atIndex:5];
    [enc setBuffer:m.bufMoeTopW offset:0 atIndex:6];
    [enc setBuffer:out_buf offset:0 atIndex:7];
    [enc setBytes:&dn_p length:sizeof(dn_p) atIndex:8];
    [enc setBuffer:(iq_buf ?: m.dummyBias) offset:0 atIndex:9];
    [enc dispatchThreadgroupsWithIndirectBuffer:m.bufMoeIndirect
        indirectBufferOffset:sizeof(MTLDispatchThreadgroupsIndirectArguments)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void encode_gemma4_moe_batched(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t eff_act,
    uint32_t batch_size
) {
    id<MTLComputeCommandEncoder> enc = *io_enc;
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    C_G4RouterP rp_m = { h, c.moe_num_experts, c.moe_top_k, c.rms_norm_eps };
    [enc setComputePipelineState:g_p_gemma4_router_prep_batch];
    [enc setBuffer:m.bufX offset:0 atIndex:0];
    [enc setBuffer:lb.moeRouterScale offset:0 atIndex:1];
    [enc setBuffer:m.bufMoeRouterIn offset:0 atIndex:2];
    [enc setBytes:&rp_m length:sizeof(rp_m) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    C_MoeRouterGemmP rgp = { c.moe_num_experts, h, batch_size, 0u };
    [enc setComputePipelineState:g_p_moe_router_gemm_f16];
    [enc setBuffer:m.bufMoeRouterIn offset:0 atIndex:0];
    [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
    [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
    [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, (batch_size + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:g_p_gemma4_router_batch];
    [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:0];
    [enc setBuffer:lb.moePerExpertScale offset:0 atIndex:1];
    [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:2];
    [enc setBuffer:m.bufMoeTopW offset:0 atIndex:3];
    [enc setBytes:&rp_m length:sizeof(rp_m) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    uint32_t m_wht = prism_quant_spec_uses_wht(lb.moeGuQuant) ? adaptive_wht_block(h, wht) : 1u;
    C_NormParams np_m2 = { h, c.rms_norm_eps, m_wht, 0u };
    [enc setComputePipelineState:g_p_rmsnorm];
    [enc setBuffer:m.bufX offset:0 atIndex:0];
    [enc setBuffer:lb.moePreNorm2 offset:0 atIndex:1];
    [enc setBuffer:m.bufNorm offset:0 atIndex:2];
    [enc setBytes:&np_m2 length:sizeof(np_m2) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    encode_moe_experts_batched(io_cmd, io_enc, m, lb, m.bufNorm, m.bufMoeOut, eff_act, batch_size);
    enc = *io_enc;

    C_NormAddParams nap_f = { h, c.rms_norm_eps, lb.layerScalar, 1u };
    [enc setComputePipelineState:g_p_moe_combine_batch];
    [enc setBuffer:m.bufMoeH1 offset:0 atIndex:0];
    [enc setBuffer:m.bufMoeOut offset:0 atIndex:1];
    [enc setBuffer:lb.moePostNorm1 offset:0 atIndex:2];
    [enc setBuffer:lb.moePostNorm2 offset:0 atIndex:3];
    [enc setBuffer:lb.mlpPostNorm offset:0 atIndex:4];
    [enc setBuffer:m.bufX offset:0 atIndex:5];
    [enc setBytes:&nap_f length:sizeof(nap_f) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void encode_sparse_moe_batched(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> norm_raw,
    id<MTLBuffer> moe_gu_in,
    uint32_t eff_act,
    int has_dense,
    uint32_t batch_size
) {
    id<MTLComputeCommandEncoder> enc = *io_enc;
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    C_MoeRouterGemmP rgp = { c.moe_num_experts, h, batch_size, 0u };
    [enc setComputePipelineState:g_p_moe_router_gemm_f16];
    [enc setBuffer:norm_raw offset:0 atIndex:0];
    [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
    [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
    [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, (batch_size + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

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

    encode_moe_experts_batched(io_cmd, io_enc, m, lb, moe_gu_in, m.bufMoeOut, eff_act, batch_size);
    enc = *io_enc;

    if (has_dense) {
        if (lb.q4SharedGateF16) {
            [enc setComputePipelineState:g_p_gated_shared_add_batch];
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
        C_NormAddParams nap = { h, c.rms_norm_eps, lb.layerScalar, 1u };
        [enc setComputePipelineState:g_p_rmsnorm_add];
        [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
        [enc setBuffer:lb.mlpPostNorm offset:0 atIndex:1];
        [enc setBuffer:m.bufX offset:0 atIndex:2];
        [enc setBytes:&nap length:sizeof(nap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        encode_vec_add_f32(enc, m.bufX, 0u, m.bufMoeOut, 0u, batch_size * h);
        if (lb.layerScalar != 1.0f) {
            C_NormAddParams nap = { h, c.rms_norm_eps, lb.layerScalar, 0u };
            [enc setComputePipelineState:g_p_rmsnorm_add];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:m.dummyBias offset:0 atIndex:1];
            [enc setBuffer:m.bufX offset:0 atIndex:2];
            [enc setBytes:&nap length:sizeof(nap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
}

#endif /* PRISM_HAL_METAL_RUNTIME_MOE_GATHER_H */
