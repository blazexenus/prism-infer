#include "metal_runtime_moe.h"
#include "metal_runtime_sampling.h"
#import "metal_qsa.h"

static void encode_rmsnorm(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> w_buf,
    id<MTLBuffer> out_buf,
    uint32_t n,
    float eps,
    uint32_t wht_block
) {
    C_NormParams np = { n, eps, adaptive_wht_block(n, wht_block), 0u };
    [enc setComputePipelineState:g_p_rmsnorm];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:w_buf offset:0 atIndex:1];
    [enc setBuffer:out_buf offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_wht_if_needed(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> data_buf,
    uint32_t n,
    uint32_t max_wht
) {
    uint32_t blk = adaptive_wht_block(n, max_wht);
    if (blk <= 1u) return;
    uint32_t n_blks = n / blk;
    uint32_t tg = blk >= 64u ? 64u : 32u;
    [enc setComputePipelineState:g_p_wht];
    [enc setBuffer:data_buf offset:0 atIndex:0];
    [enc setBytes:&n length:sizeof(n) atIndex:1];
    [enc setBytes:&blk length:sizeof(blk) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void encode_full_attn_layer(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> norm_raw,
    id<MTLBuffer> norm_wht,
    uint32_t pos,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t l_kv_heads = lb.numKvHeads;
    uint32_t l_head_dim = lb.headDim;
    uint32_t q_dim = c.num_q_heads * l_head_dim;
    uint32_t kv_dim = l_kv_heads * l_head_dim;
    uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
    id<MTLBuffer> q_dst = c.attn_output_gate ? m.bufQRaw : m.bufQ;

    id<MTLBuffer> q_buf_used = m.bufQ;
    id<MTLBuffer> k_buf_used = m.bufK;
    id<MTLBuffer> v_buf_used = m.bufV;
    size_t k_off_used = 0u;
    size_t v_off_used = 0u;

    int is_kv_shared = (lb.kvSourceLayer >= 0);
    if (!is_kv_shared && lb.qkvFused && m.bufQkvAll) {
        uint32_t total_qkv = q_out_dim + 2u * kv_dim;
        id<MTLBuffer> qkv_in = prism_quant_spec_uses_wht(lb.qkvFusedQuant) ? norm_wht : norm_raw;
        encode_gemv_quant_spec_off(enc, m, qkv_in, 0u, lb.qkvW, lb.qkvS, lb.qkvB, m.bufQkvAll, 0u, total_qkv, h, c.group_size, lb.qkvFusedQuant, 0u);
        if (c.attn_output_gate) {
            C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, 0u };
            [enc setComputePipelineState:g_p_split_q_gate];
            [enc setBuffer:m.bufQkvAll offset:0 atIndex:0];
            [enc setBuffer:m.bufQ offset:0 atIndex:1];
            [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(q_dim, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(q_dim < 256u ? q_dim : 256u, 1, 1)];
        } else {
            q_buf_used = m.bufQkvAll;
        }
        k_buf_used = m.bufQkvAll;
        k_off_used = (size_t)q_out_dim * sizeof(float);
        v_buf_used = m.bufQkvAll;
        v_off_used = (size_t)(q_out_dim + kv_dim) * sizeof(float);
    } else {
        PrismMetalQuantSpec sq = lb.slotQuants.slots[SLOT_Q];
        encode_gemv_quant_spec_off(enc, m, prism_quant_spec_uses_wht(sq) ? norm_wht : norm_raw, 0u, lb.qW, lb.qS, lb.qB, q_dst, 0u, q_out_dim, h, c.group_size, sq, 0u);
        if (c.attn_output_gate) {
            C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, 0u };
            [enc setComputePipelineState:g_p_split_q_gate];
            [enc setBuffer:m.bufQRaw offset:0 atIndex:0];
            [enc setBuffer:m.bufQ offset:0 atIndex:1];
            [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(q_dim, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(q_dim < 256u ? q_dim : 256u, 1, 1)];
        }
        if (!is_kv_shared) {
            PrismMetalQuantSpec sk = lb.slotQuants.slots[SLOT_K];
            PrismMetalQuantSpec sv = lb.slotQuants.slots[SLOT_V];
            encode_gemv_quant_spec_off(enc, m, prism_quant_spec_uses_wht(sk) ? norm_wht : norm_raw, 0u, lb.kW, lb.kS, lb.kB, m.bufK, 0u, kv_dim, h, c.group_size, sk, 0u);
            encode_gemv_quant_spec_off(enc, m, prism_quant_spec_uses_wht(sv) ? norm_wht : norm_raw, 0u, lb.vW, lb.vS, lb.vB, m.bufV, 0u, kv_dim, h, c.group_size, sv, 0u);
        }
    }

    PrismMetalLayerBuffers* kv_lb = is_kv_shared ? m.layers[(uint32_t)lb.kvSourceLayer] : lb;
    encode_rope_kv_with_inv_freq(
        enc, m, lb, kv_lb, q_buf_used, k_buf_used, k_off_used, v_buf_used, v_off_used,
        pos, 0u, 0u, NULL, 1u, mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1);

    float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
    uint32_t cur_seq = pos + 1u;
    uint32_t has_sinks = (lb.attnSinks != nil) ? 1u : 0u;
    if (lb.hasQsa) {
        if (prism_qsa_encode_attention(enc, m, lb, kv_lb, norm_raw, norm_wht, q_buf_used, 0u, pos, 1u) != 0) {
            return;
        }
    } else if (lb.slidingWindow == 0u && cur_seq > 256u && m.bufFdPartO) {
        uint32_t num_splits = (cur_seq >= 16384u) ? 64u : ((cur_seq >= 4096u) ? 32u : ((cur_seq >= 1024u) ? 16u : 8u));
        C_AttnParams ap = {
            c.num_q_heads, l_kv_heads, l_head_dim, cur_seq, c.max_seq_len,
            0u, attn_scale, c.attn_logit_softcap, 0u, kv_lb.kvCap, num_splits,
            m.kvDtype, m.activeKvSlot * kv_lb.kvCap, 0u, 0u, has_sinks
        };
        [enc setComputePipelineState:g_p_fd_split];
        [enc setBuffer:q_buf_used offset:0 atIndex:0];
        [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
        [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
        [enc setBuffer:kv_lb.kScale offset:0 atIndex:3];
        [enc setBuffer:kv_lb.vScale offset:0 atIndex:4];
        [enc setBuffer:m.bufFdPartO offset:0 atIndex:5];
        [enc setBuffer:m.bufFdPartM offset:0 atIndex:6];
        [enc setBuffer:m.bufFdPartL offset:0 atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:g_p_fd_reduce];
        [enc setBuffer:m.bufFdPartO offset:0 atIndex:0];
        [enc setBuffer:m.bufFdPartM offset:0 atIndex:1];
        [enc setBuffer:m.bufFdPartL offset:0 atIndex:2];
        [enc setBuffer:m.bufAttn offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        C_AttnParams ap = {
            c.num_q_heads, l_kv_heads, l_head_dim, cur_seq, c.max_seq_len,
            lb.slidingWindow, attn_scale, c.attn_logit_softcap, 0u, kv_lb.kvCap, 1u,
            m.kvDtype, m.activeKvSlot * kv_lb.kvCap, 0u, 0u, has_sinks
        };
        [enc setComputePipelineState:g_p_attn];
        [enc setBuffer:q_buf_used offset:0 atIndex:0];
        [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
        [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
        [enc setBuffer:m.bufAttn offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc setBuffer:kv_lb.kScale offset:0 atIndex:5];
        [enc setBuffer:kv_lb.vScale offset:0 atIndex:6];
        [enc setBuffer:m.dummyBias offset:0 atIndex:7];
        [enc setBuffer:m.dummyBias offset:0 atIndex:8];
        [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    PrismMetalQuantSpec so = lb.slotQuants.slots[SLOT_O];
    int o_wht_on = prism_quant_spec_uses_wht(so);
    uint32_t o_wht = o_wht_on ? adaptive_wht_block(q_dim, c.wht_block_size) : 1u;
    if (c.attn_output_gate) {
        uint32_t fused_wht = (o_wht == 128u && (q_dim & 127u) == 0u) ? 128u : 1u;
        [enc setComputePipelineState:g_p_mul_sigmoid];
        [enc setBuffer:m.bufAttn offset:0 atIndex:0];
        [enc setBuffer:m.bufAttnGate offset:0 atIndex:1];
        [enc setBytes:&q_dim length:sizeof(q_dim) atIndex:2];
        [enc setBytes:&fused_wht length:sizeof(fused_wht) atIndex:3];
        if (fused_wht == 128u) {
            [enc dispatchThreadgroups:MTLSizeMake(q_dim / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            uint32_t tg = 128u;
            [enc dispatchThreadgroups:MTLSizeMake((q_dim + tg - 1u) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        if (o_wht_on && fused_wht != 128u) {
            encode_wht_if_needed(enc, m.bufAttn, q_dim, c.wht_block_size);
        }
    } else if (o_wht_on) {
        encode_wht_if_needed(enc, m.bufAttn, q_dim, c.wht_block_size);
    }
    if (lb.attnPostNorm) {
        encode_gemv_quant_spec_off(enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufNorm, 0u, h, q_dim, c.group_size, so, 0u);
        C_NormAddParams nap = { h, c.rms_norm_eps, 1.0f, 1u };
        [enc setComputePipelineState:g_p_rmsnorm_add];
        [enc setBuffer:m.bufNorm offset:0 atIndex:0];
        [enc setBuffer:lb.attnPostNorm offset:0 atIndex:1];
        [enc setBuffer:m.bufX offset:0 atIndex:2];
        [enc setBytes:&nap length:sizeof(nap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t add_res = (c.qwen4_hc_count > 0u) ? 0u : 1u;
        encode_gemv_quant_spec_off(enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufX, 0u, h, q_dim, c.group_size, so, add_res);
    }
}

static void encode_gdn_layer(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    id<MTLBuffer> norm_raw,
    id<MTLBuffer> norm_wht,
    uint32_t pos
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t key_dim = c.gdn_num_k_heads * c.gdn_k_head_dim;
    uint32_t value_dim = c.gdn_num_v_heads * c.gdn_v_head_dim;
    uint32_t conv_dim = 2u * key_dim + value_dim;
    uint32_t reset_state = (pos == 0u) ? 1u : 0u;

    id<MTLBuffer> qkv_buf = m.bufGdnQkv;
    id<MTLBuffer> z_buf = m.bufGdnZ;
    id<MTLBuffer> a_buf = m.bufGdnA;
    id<MTLBuffer> b_buf = m.bufGdnB;
    size_t z_off = 0u, a_off = 0u, b_off = 0u;
    if (lb.gdnFused && m.bufGdnAll) {
        uint32_t all_dim = conv_dim + value_dim + 2u * c.gdn_num_v_heads;
        id<MTLBuffer> gin = prism_quant_spec_uses_wht(lb.gdnFusedQuant) ? norm_wht : norm_raw;
        encode_gemv_quant_spec_off(enc, m, gin, 0u, lb.gdnInAllW, lb.gdnInAllS, nil, m.bufGdnAll, 0u, all_dim, h, c.group_size, lb.gdnFusedQuant, 0u);
        qkv_buf = m.bufGdnAll;
        z_buf = m.bufGdnAll;
        z_off = (size_t)conv_dim * sizeof(float);
        a_buf = m.bufGdnAll;
        a_off = (size_t)(conv_dim + value_dim) * sizeof(float);
        b_buf = m.bufGdnAll;
        b_off = (size_t)(conv_dim + value_dim + c.gdn_num_v_heads) * sizeof(float);
    } else {
        PrismMetalQuantSpec sqkv = lb.slotQuants.slots[SLOT_GDN_QKV];
        PrismMetalQuantSpec sz = lb.slotQuants.slots[SLOT_GDN_Z];
        PrismMetalQuantSpec sa = lb.slotQuants.slots[SLOT_GDN_A];
        PrismMetalQuantSpec sb = lb.slotQuants.slots[SLOT_GDN_B];
        encode_gemv_quant_spec_off(enc, m, prism_quant_spec_uses_wht(sqkv) ? norm_wht : norm_raw, 0u, lb.gdnInQkvW, lb.gdnInQkvS, nil, m.bufGdnQkv, 0u, conv_dim, h, c.group_size, sqkv, 0u);
        encode_gemv_quant_spec_off(enc, m, prism_quant_spec_uses_wht(sz) ? norm_wht : norm_raw, 0u, lb.gdnInZW, lb.gdnInZS, nil, m.bufGdnZ, 0u, value_dim, h, c.group_size, sz, 0u);
        encode_gemv_quant_spec_off(enc, m, prism_quant_spec_uses_wht(sa) ? norm_wht : norm_raw, 0u, lb.gdnInAW, lb.gdnInAS, nil, m.bufGdnA, 0u, c.gdn_num_v_heads, h, c.group_size, sa, 0u);
        encode_gemv_quant_spec_off(enc, m, prism_quant_spec_uses_wht(sb) ? norm_wht : norm_raw, 0u, lb.gdnInBW, lb.gdnInBS, nil, m.bufGdnB, 0u, c.gdn_num_v_heads, h, c.group_size, sb, 0u);
    }

    NSUInteger conv_slot_off = (NSUInteger)((size_t)m.activeKvSlot * lb.convSlotBytes);
    NSUInteger ssm_slot_off = (NSUInteger)((size_t)m.activeKvSlot * lb.ssmSlotBytes);
    C_GdnConvParams cp = { conv_dim, c.gdn_conv_kernel, reset_state, 1u, 0u };
    [enc setComputePipelineState:g_p_gdn_conv];
    [enc setBuffer:qkv_buf offset:0 atIndex:0];
    [enc setBuffer:lb.gdnConv1dW offset:0 atIndex:1];
    [enc setBuffer:lb.convState offset:conv_slot_off atIndex:2];
    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(conv_dim < 256u ? conv_dim : 256u, 1, 1)];

    uint32_t gdn_flags = reset_state | ((c.attn_flags & 64u) ? 2u : 0u);
    C_GdnRecurParams rp = {
        c.gdn_num_k_heads, c.gdn_k_head_dim, c.gdn_num_v_heads, c.gdn_v_head_dim,
        key_dim, gdn_flags, 1u, 0u, 0u
    };
    uint32_t v_tiles = (c.gdn_v_head_dim + 31u) / 32u;
    if (c.gdn_k_head_dim <= 128u && g_p_gdn_recur_decode != nil) {
        [enc setComputePipelineState:g_p_gdn_recur_decode];
        [enc setBuffer:qkv_buf offset:0 atIndex:0];
        [enc setBuffer:a_buf offset:a_off atIndex:1];
        [enc setBuffer:b_buf offset:b_off atIndex:2];
        [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
        [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
        [enc setBuffer:lb.ssmState offset:ssm_slot_off atIndex:5];
        [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:g_p_gdn_recur];
        [enc setBuffer:qkv_buf offset:0 atIndex:0];
        [enc setBuffer:a_buf offset:a_off atIndex:1];
        [enc setBuffer:b_buf offset:b_off atIndex:2];
        [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
        [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
        [enc setBuffer:lb.ssmState offset:ssm_slot_off atIndex:5];
        [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    PrismMetalQuantSpec sout = lb.slotQuants.slots[SLOT_GDN_OUT];
    int out_wht_on = prism_quant_spec_uses_wht(sout);
    uint32_t out_blk = out_wht_on ? adaptive_wht_block(value_dim, c.wht_block_size) : 1u;
    uint32_t fused_wht = (c.gdn_v_head_dim == 128u && out_blk == 128u) ? 128u : 1u;
    uint32_t gate_sig = (c.attn_flags & 8u) ? 1u : 0u;
    C_GdnNormParams np = { c.gdn_num_v_heads, c.gdn_v_head_dim, c.rms_norm_eps, fused_wht, 0u, gate_sig };
    [enc setComputePipelineState:g_p_gdn_norm];
    [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
    [enc setBuffer:z_buf offset:z_off atIndex:1];
    [enc setBuffer:lb.gdnNormW offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (out_wht_on && fused_wht != 128u) {
        encode_wht_if_needed(enc, m.bufGdnOut, value_dim, c.wht_block_size);
    }
    uint32_t add_res = (c.qwen4_hc_count > 0u) ? 0u : 1u;
    encode_gemv_quant_spec_off(enc, m, m.bufGdnOut, 0u, lb.gdnOutW, lb.gdnOutS, nil, m.bufX, 0u, h, value_dim, c.group_size, sout, add_res);
}

static void encode_q4_hc_read(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> hc_norm,
    id<MTLBuffer> hc_down_f16,
    id<MTLBuffer> hc_up_f16,
    id<MTLBuffer> hc_inj_f16,
    id<MTLBuffer> out_raw,
    id<MTLBuffer> out_wht,
    uint32_t wht_block,
    uint32_t write_raw,
    int pre_normed
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    uint32_t lr = c.qwen4_hc_lowrank;
    uint32_t has_inj = hc_inj_f16 ? 1u : 0u;
    uint32_t blk = adaptive_wht_block(h, wht_block);
    uint32_t fused_wht = (blk == 128u && (h & 127u) == 0u) ? 128u : 1u;
    C_Q4HcP hp = { hc, h, lr, c.rms_norm_eps, has_inj, fused_wht, write_raw };

    if (!pre_normed) {
        [enc setComputePipelineState:g_p_q4_hc_norm];
        [enc setBuffer:m.bufHcStreams offset:0 atIndex:0];
        [enc setBuffer:hc_norm offset:0 atIndex:1];
        [enc setBuffer:m.bufHcNormed offset:0 atIndex:2];
        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc setComputePipelineState:g_p_q4_hc_down];
    [enc setBuffer:m.bufHcNormed offset:0 atIndex:0];
    [enc setBuffer:hc_down_f16 offset:0 atIndex:1];
    [enc setBuffer:(hc_inj_f16 ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:m.bufHcLow offset:0 atIndex:3];
    [enc setBuffer:m.bufHcInject offset:0 atIndex:4];
    [enc setBytes:&hp length:sizeof(hp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(lr + (has_inj ? hc : 0u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:g_p_q4_hc_up];
    [enc setBuffer:m.bufHcNormed offset:0 atIndex:0];
    [enc setBuffer:m.bufHcLow offset:0 atIndex:1];
    [enc setBuffer:hc_up_f16 offset:0 atIndex:2];
    [enc setBuffer:(out_raw ?: m.dummyBias) offset:0 atIndex:3];
    [enc setBuffer:out_wht offset:0 atIndex:4];
    [enc setBytes:&hp length:sizeof(hp) atIndex:5];
    if (fused_wht == 128u && hc == 4u) {
        [enc dispatchThreadgroups:MTLSizeMake(h / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((h + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        encode_wht_if_needed(enc, out_wht, h, wht_block);
    }
}

static int ensure_qwen4_batch_buffers_locked(PrismMetalGraphModel* m, uint32_t batch_size) {
    if (batch_size <= 1u) return 1;
    uint32_t hc = m.cfg.qwen4_hc_count;
    uint32_t h = m.cfg.hidden_size;
    uint32_t lr = m.cfg.qwen4_hc_lowrank;
    if (hc == 0u || h == 0u || lr == 0u) return 0;
    if (m.q4BatchCap >= batch_size && m.bufHcStreams && m.bufHcNormed && m.bufHcLow &&
        m.bufHcInject && m.bufQ4SharedGate && m.bufMoeOut &&
        [m.bufMoeOut length] >= (size_t)batch_size * h * sizeof(float)) {
        if (m.cfg.moe_num_experts == 0u ||
            ([m.bufMoeRouterLogits length] >= (size_t)batch_size * m.cfg.moe_num_experts * sizeof(float) &&
             [m.bufMoeTopIdx length] >= (size_t)batch_size * (m.cfg.moe_top_k ? m.cfg.moe_top_k : 1u) * sizeof(uint32_t))) {
            return 1;
        }
    }
    uint32_t new_cap = (batch_size <= 64u) ? 64u : ((batch_size <= 512u) ? 512u : batch_size);
    if (m.q4BatchCap > new_cap) new_cap = m.q4BatchCap;
    size_t hc_h = (size_t)hc * h;
    id<MTLBuffer> bStr = [g_dev newBufferWithLength:(size_t)new_cap * hc_h * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bNrm = [g_dev newBufferWithLength:(size_t)new_cap * hc_h * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bLow = [g_dev newBufferWithLength:(size_t)new_cap * lr * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bInj = [g_dev newBufferWithLength:(size_t)new_cap * hc * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSg = [g_dev newBufferWithLength:(size_t)new_cap * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMo = [g_dev newBufferWithLength:(size_t)new_cap * h * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMh1 = m.bufMoeH1;
    if (!bMh1 || [bMh1 length] < (size_t)new_cap * h * sizeof(float)) {
        bMh1 = [g_dev newBufferWithLength:(size_t)new_cap * h * sizeof(float) options:MTLResourceStorageModeShared];
    }
    if (!bStr || !bNrm || !bLow || !bInj || !bSg || !bMo || !bMh1) return 0;
    if (m.cfg.moe_num_experts > 0u) {
        size_t tk = m.cfg.moe_top_k > 0u ? m.cfg.moe_top_k : 1u;
        size_t ne = m.cfg.moe_num_experts;
        if (!m.bufMoeRouterLogits || [m.bufMoeRouterLogits length] < (size_t)new_cap * ne * sizeof(float)) {
            m.bufMoeRouterLogits = [g_dev newBufferWithLength:(size_t)new_cap * ne * sizeof(float) options:MTLResourceStorageModeShared];
        }
        if (!m.bufMoeTopIdx || [m.bufMoeTopIdx length] < (size_t)new_cap * tk * sizeof(uint32_t)) {
            m.bufMoeTopIdx = [g_dev newBufferWithLength:(size_t)new_cap * tk * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        }
        if (!m.bufMoeTopW || [m.bufMoeTopW length] < (size_t)new_cap * tk * sizeof(float)) {
            m.bufMoeTopW = [g_dev newBufferWithLength:(size_t)new_cap * tk * sizeof(float) options:MTLResourceStorageModeShared];
        }
        if (!m.bufMoeRouterIn || [m.bufMoeRouterIn length] < (size_t)new_cap * h * sizeof(float)) {
            m.bufMoeRouterIn = [g_dev newBufferWithLength:(size_t)new_cap * h * sizeof(float) options:MTLResourceStorageModeShared];
        }
        if (!m.bufMoeRouterLogits || !m.bufMoeTopIdx || !m.bufMoeTopW || !m.bufMoeRouterIn) return 0;
    }
    m.bufHcStreams = bStr;
    m.bufHcNormed = bNrm;
    m.bufHcLow = bLow;
    m.bufHcInject = bInj;
    m.bufQ4SharedGate = bSg;
    m.bufMoeOut = bMo;
    m.bufMoeH1 = bMh1;
    m.q4BatchCap = new_cap;
    return 1;
}

static void encode_q4_hc_read_batch(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> hc_norm,
    id<MTLBuffer> hc_down_f16,
    id<MTLBuffer> hc_up_f16,
    id<MTLBuffer> hc_inj_f16,
    id<MTLBuffer> out_raw,
    id<MTLBuffer> out_wht,
    uint32_t wht_block,
    uint32_t write_raw,
    int pre_normed,
    uint32_t batch_size
) {
    if (batch_size <= 1u) {
        encode_q4_hc_read(enc, m, hc_norm, hc_down_f16, hc_up_f16, hc_inj_f16,
                          out_raw, out_wht, wht_block, write_raw, pre_normed);
        return;
    }
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    uint32_t lr = c.qwen4_hc_lowrank;
    uint32_t has_inj = hc_inj_f16 ? 1u : 0u;
    uint32_t blk = adaptive_wht_block(h, wht_block);
    uint32_t fused_wht = (blk == 128u && (h & 127u) == 0u) ? 128u : 1u;
    C_Q4HcP hp = { hc, h, lr, c.rms_norm_eps, has_inj, fused_wht, write_raw };

    if (!pre_normed) {
        [enc setComputePipelineState:g_p_q4_hc_norm_batch];
        [enc setBuffer:m.bufHcStreams offset:0 atIndex:0];
        [enc setBuffer:hc_norm offset:0 atIndex:1];
        [enc setBuffer:m.bufHcNormed offset:0 atIndex:2];
        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(hc, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc setComputePipelineState:g_p_q4_hc_down_batch];
    [enc setBuffer:m.bufHcNormed offset:0 atIndex:0];
    [enc setBuffer:hc_down_f16 offset:0 atIndex:1];
    [enc setBuffer:(hc_inj_f16 ?: m.dummyBias) offset:0 atIndex:2];
    [enc setBuffer:m.bufHcLow offset:0 atIndex:3];
    [enc setBuffer:m.bufHcInject offset:0 atIndex:4];
    [enc setBytes:&hp length:sizeof(hp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(lr + (has_inj ? hc : 0u), batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:g_p_q4_hc_up_batch];
    [enc setBuffer:m.bufHcNormed offset:0 atIndex:0];
    [enc setBuffer:m.bufHcLow offset:0 atIndex:1];
    [enc setBuffer:hc_up_f16 offset:0 atIndex:2];
    [enc setBuffer:(out_raw ?: m.dummyBias) offset:0 atIndex:3];
    [enc setBuffer:out_wht offset:0 atIndex:4];
    [enc setBytes:&hp length:sizeof(hp) atIndex:5];
    if (fused_wht == 128u && hc == 4u) {
        [enc dispatchThreadgroups:MTLSizeMake(h / 128u, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((h + 127u) / 128u, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (blk > 1u && (h % blk) == 0u) {
            uint32_t total_n = batch_size * h;
            uint32_t n_blks = total_n / blk;
            uint32_t tg = blk >= 64u ? 64u : 32u;
            [enc setComputePipelineState:g_p_wht];
            [enc setBuffer:out_wht offset:0 atIndex:0];
            [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
            [enc setBytes:&blk length:sizeof(blk) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }
}

static void encode_lm_head_projection_off(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> norm_buf,
    NSUInteger norm_off
) {
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    if (m.lmHeadW) {
        uint32_t lm_gs = (m.lmHeadGroupSize > 0u) ? m.lmHeadGroupSize : c.group_size;
        encode_gemv_quant_spec_off(
            enc, m, norm_buf, norm_off, m.lmHeadW, m.lmHeadS, nil, m.bufLogits, 0u,
            c.vocab_size, h, lm_gs, m.lmHeadQuant, 0u);
    } else if (m.embedF16) {
        C_GemvF16Params pf = { c.vocab_size, h };
        [enc setComputePipelineState:g_p_gemv_f16];
        [enc setBuffer:norm_buf offset:norm_off atIndex:0];
        [enc setBuffer:m.embedF16 offset:0 atIndex:1];
        [enc setBuffer:m.bufLogits offset:0 atIndex:2];
        [enc setBytes:&pf length:sizeof(pf) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        m.encodeError = YES;
    }
}

typedef struct {
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t has_shared_gate;
    uint32_t no_norm_topk;
    uint32_t moe_mode;
    uint32_t has_bias;
    uint32_t has_expert_scale;
} C_Q4RouterExP;

static inline int prism_model_has_q4_ple(PrismMetalGraphModel* m) {
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.hasQ4Ple) return 1;
    }
    return 0;
}

static int encode_qwen4_single_token(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    uint32_t token_id,
    uint32_t pos,
    int compute_logits,
    int compute_argmax,
    const float* custom_embed,
    uint32_t argmax_slot,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1
) {
    id<MTLComputeCommandEncoder> enc = *io_enc;
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    uint32_t wht = c.wht_block_size;
    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;

    if (custom_embed != NULL) {
        float* dst = (float*)[m.bufHcStreams contents];
        for (uint32_t s = 0u; s < hc; ++s) {
            memcpy(dst + (size_t)s * h, custom_embed, (size_t)h * sizeof(float));
        }
    } else {
        encode_embed_lookup_single(enc, m, m.bufHcStreams, token_id, hc, emb_scale);
    }

    int hc_pre_normed = 0;
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        PrismMetalLayerBuffers* lb = m.layers[l];

        id<MTLBuffer> q4_ple_src = lb.q4PleEmbed ? lb.q4PleEmbed : m.bufQ4PleEmbed;
        if (lb.hasQ4Ple && lb.q4PleKeyW && q4_ple_src) {
            uint32_t q4_slot = m.activeKvSlot;
            NSUInteger q4_ring_off = (NSUInteger)((size_t)q4_slot * lb.q4PleSlotRingBytes);
            uint32_t reset_state = (pos == 0u || [lb q4PleNeedsResetForSlot:q4_slot] || pos != [lb q4PleNextPosForSlot:q4_slot]) ? 1u : 0u;
            uint32_t cur = (lb.q4PleStateLen > 0u)
                ? (reset_state ? 0u : ([lb q4PleConvCursorForSlot:q4_slot] % lb.q4PleStateLen))
                : 0u;
            uint32_t pe = lb.q4PleEmbedDim;
            PrismMetalQuantSpec pqk = { lb.q4PleKeyW4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u };
            PrismMetalQuantSpec pqv = { lb.q4PleValW4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u };
            int need_ple_wht = prism_quant_spec_uses_wht(pqk) || prism_quant_spec_uses_wht(pqv);
            if (need_ple_wht) {
                encode_copy_wht_batch(enc, q4_ple_src, m.bufNorm, pe, 1u, wht);
            }
            id<MTLBuffer> ple_key_in = prism_quant_spec_uses_wht(pqk) ? m.bufNorm : q4_ple_src;
            id<MTLBuffer> ple_val_in = prism_quant_spec_uses_wht(pqv) ? m.bufNorm : q4_ple_src;
            encode_gemv_quant_spec_off(enc, m, ple_key_in, 0u, lb.q4PleKeyW, lb.q4PleKeyS, nil, m.bufQ4PleKey, 0u, hc * h, pe, c.group_size, pqk, 0u);
            encode_gemv_quant_spec_off(enc, m, ple_val_in, 0u, lb.q4PleValW, lb.q4PleValS, nil, m.bufQ4PleVal, 0u, h, pe, c.group_size, pqv, 0u);

            C_Q4PleP pp = { hc, h, lb.q4PleConvKernel, lb.q4PleConvDilation, lb.q4PleStateLen, cur, c.rms_norm_eps, reset_state };
            [enc setComputePipelineState:g_p_q4_ple];
            [enc setBuffer:m.bufQ4PleKey offset:0 atIndex:0];
            [enc setBuffer:m.bufQ4PleVal offset:0 atIndex:1];
            [enc setBuffer:lb.q4PleNormKey offset:0 atIndex:2];
            [enc setBuffer:lb.q4PleNormQuery offset:0 atIndex:3];
            [enc setBuffer:lb.q4PleNormConv offset:0 atIndex:4];
            [enc setBuffer:lb.q4PleConvW offset:0 atIndex:5];
            [enc setBuffer:lb.q4PleConvRing offset:q4_ring_off atIndex:6];
            [enc setBuffer:m.bufHcStreams offset:0 atIndex:7];
            [enc setBytes:&pp length:sizeof(pp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (lb.q4PleStateLen > 0u) {
                [lb setQ4PleConvCursor:((cur + 1u) % lb.q4PleStateLen) forSlot:q4_slot];
            } else {
                [lb setQ4PleConvCursor:0u forSlot:q4_slot];
            }
            [lb setQ4PleNeedsReset:NO forSlot:q4_slot];
            [lb setQ4PleNextPos:(pos + 1u) forSlot:q4_slot];
            hc_pre_normed = 0;
        }

        /* Attention / GDN block */
        int need_raw = 0, need_wht = 0;
        layer_in_norm_flags(lb, &need_raw, &need_wht);
        prism_qsa_adjust_in_norm_flags(lb, &need_raw, &need_wht);
        id<MTLBuffer> attn_raw = m.bufNorm;
        id<MTLBuffer> attn_wht = m.bufNorm;
        if (need_raw && need_wht && adaptive_wht_block(h, wht) > 1u && m.bufNormWht) {
            encode_q4_hc_read(enc, m, lb.q4AttnHcNorm, lb.q4AttnHcDownF16, lb.q4AttnHcUpF16, lb.q4AttnHcInjF16, m.bufNorm, m.bufNormWht, wht, 1u, hc_pre_normed);
            attn_wht = m.bufNormWht;
        } else {
            encode_q4_hc_read(enc, m, lb.q4AttnHcNorm, lb.q4AttnHcDownF16, lb.q4AttnHcUpF16, lb.q4AttnHcInjF16, nil, m.bufNorm, need_wht ? wht : 1u, 0u, hc_pre_normed);
        }
        if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
            encode_full_attn_layer(enc, m, lb, attn_raw, attn_wht, pos, mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1);
        } else {
            encode_gdn_layer(enc, m, lb, attn_raw, attn_wht, pos);
        }
        C_Q4HcP inj_attn_p = { hc, h, c.qwen4_hc_lowrank, c.rms_norm_eps, 0u, 1u, 0u };
        [enc setComputePipelineState:g_p_q4_hc_inj_norm];
        [enc setBuffer:m.bufX offset:0 atIndex:0];
        [enc setBuffer:m.dummyBias offset:0 atIndex:1];
        [enc setBuffer:m.dummyBias offset:0 atIndex:2];
        [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
        [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
        [enc setBuffer:lb.q4MlpHcNorm offset:0 atIndex:5];
        [enc setBuffer:m.bufHcNormed offset:0 atIndex:6];
        [enc setBytes:&inj_attn_p length:sizeof(inj_attn_p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        int has_dense = (lb.moeHasDenseMlp != 0u);
        int has_moe = (c.moe_num_experts > 0u && (lb.moeGateUpW != nil || lb.moeExternalTiered != 0u));
        int mlp_wht = (has_dense && (prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_GATE]) || prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_UP])))
            || (has_moe && prism_quant_spec_uses_wht(lb.moeGuQuant));
        encode_q4_hc_read(enc, m, lb.q4MlpHcNorm, lb.q4MlpHcDownF16, lb.q4MlpHcUpF16, lb.q4MlpHcInjF16, m.bufX, m.bufNorm, mlp_wht ? wht : 1u, 1u, 1);

        int dense_overlapped = 0;
        if (has_moe) {
            if (lb.moeExternalTiered != 0u && !prism_ext_moe_ensure_batch_buffers_locked(m, 1u)) {
                if (*io_enc) { [*io_enc endEncoding]; *io_enc = nil; }
                *io_cmd = nil;
                return -1;
            }
            uint32_t has_sg = lb.q4SharedGateF16 ? 1u : 0u;
            uint32_t no_norm_tk = (c.attn_flags & 32u) ? 1u : 0u;
            C_GemvF16Params rgp = { c.moe_num_experts, h };
            [enc setComputePipelineState:g_p_moe_router_gemv];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
            [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
            [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            encode_add_router_linear_bias(enc, lb, m.bufMoeRouterLogits, c.moe_num_experts, 1u);

            C_Q4RouterExP rp_q4 = {
                h, c.moe_num_experts, c.moe_top_k, has_sg, no_norm_tk, c.moe_mode,
                lb.moeRouterBias ? 1u : 0u, lb.moePerExpertScale ? 1u : 0u
            };
            [enc setComputePipelineState:g_p_q4_router];
            [enc setBuffer:m.bufX offset:0 atIndex:0];
            [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:1];
            [enc setBuffer:(lb.q4SharedGateF16 ?: m.dummyBias) offset:0 atIndex:2];
            [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:3];
            [enc setBuffer:m.bufMoeTopW offset:0 atIndex:4];
            [enc setBuffer:m.bufQ4SharedGate offset:0 atIndex:5];
            [enc setBytes:&rp_q4 length:sizeof(rp_q4) atIndex:6];
            [enc setBuffer:(lb.moeRouterBias ?: m.dummyBias) offset:0 atIndex:7];
            [enc setBuffer:(lb.moePerExpertScale ?: m.dummyBias) offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            id<MTLBuffer> moe_in = prism_quant_spec_uses_wht(lb.moeGuQuant) ? m.bufNorm : m.bufX;
            if (lb.moeExternalTiered != 0u) {
                uint32_t eff_act = effective_mlp_act_kind(c);
                int has_la = encode_ext_moe_lookahead_router_if_enabled(enc, m, lb, m.bufX, 1u);
                if (exec_external_tiered_moe_with_overlap(
                        io_cmd, io_enc, m, lb, l, moe_in, m.bufMoeOut, eff_act, 1u,
                        has_dense, m.bufX, m.bufNorm, m.bufMoeH1, has_la) != 0) {
                    return -1;
                }
                enc = *io_enc;
                dense_overlapped = has_dense;
            } else {
                encode_moe_experts_token(enc, m, lb, moe_in, 0u, m.bufMoeOut);
            }
        }
        if (has_dense && !dense_overlapped) {
            encode_dense_mlp_stage(enc, m, lb, m.bufX, m.bufNorm, has_moe ? m.bufMoeH1 : m.bufMoeOut, 0u, 1u);
        }

        id<MTLBuffer> next_norm = nil;
        if (l + 1u < c.num_layers) {
            if (!m.layers[l + 1u].hasQ4Ple) {
                next_norm = m.layers[l + 1u].q4AttnHcNorm;
            }
        } else if (compute_logits || compute_argmax) {
            next_norm = m.q4FinalHcNorm;
        }
        uint32_t with_shared = (has_moe && has_dense) ? 1u : 0u;
        if (next_norm) {
            C_Q4HcP inj_mlp_p = { hc, h, c.qwen4_hc_lowrank, c.rms_norm_eps, with_shared, 1u, 0u };
            [enc setComputePipelineState:g_p_q4_hc_inj_norm];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
            [enc setBuffer:m.bufMoeH1 offset:0 atIndex:1];
            [enc setBuffer:m.bufQ4SharedGate offset:0 atIndex:2];
            [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
            [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
            [enc setBuffer:next_norm offset:0 atIndex:5];
            [enc setBuffer:m.bufHcNormed offset:0 atIndex:6];
            [enc setBytes:&inj_mlp_p length:sizeof(inj_mlp_p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            hc_pre_normed = 1;
        } else {
            [enc setComputePipelineState:g_p_q4_hc_inj];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
            [enc setBuffer:m.bufMoeH1 offset:0 atIndex:1];
            [enc setBuffer:m.bufQ4SharedGate offset:0 atIndex:2];
            [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
            [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
            [enc setBytes:&h length:sizeof(h) atIndex:5];
            [enc setBytes:&hc length:sizeof(hc) atIndex:6];
            [enc setBytes:&with_shared length:sizeof(with_shared) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(h, 1, 1) threadsPerThreadgroup:MTLSizeMake(h < 256u ? h : 256u, 1, 1)];
            hc_pre_normed = 0;
        }
    }

    if (compute_logits || compute_argmax) {
        uint32_t lm_wht = (m.lmHeadW && !m.lmHeadNoWht && prism_quant_spec_uses_wht(m.lmHeadQuant)) ? wht : 1u;
        encode_q4_hc_read(enc, m, m.q4FinalHcNorm, m.q4FinalHcDownF16, m.q4FinalHcUpF16, nil, nil, m.bufNorm, lm_wht, 0u, hc_pre_normed);
        encode_lm_head_projection(enc, m, m.bufNorm);
        if (c.final_logit_softcap > 0.0f) {
            uint32_t vs = c.vocab_size;
            float cap = c.final_logit_softcap;
            [enc setComputePipelineState:g_p_softcap];
            [enc setBuffer:m.bufLogits offset:0 atIndex:0];
            [enc setBytes:&vs length:sizeof(vs) atIndex:1];
            [enc setBytes:&cap length:sizeof(cap) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(vs, 1, 1) threadsPerThreadgroup:MTLSizeMake(vs < 256u ? vs : 256u, 1, 1)];
        }
        if (compute_argmax) {
            encode_argmax_f32_off(enc, m, m.bufLogits, 0u, argmax_slot, c.vocab_size);
        }
    }
    return 0;
}

static int encode_single_token_mrope(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    uint32_t token_id,
    uint32_t pos,
    int compute_logits,
    int compute_argmax,
    const float* custom_embed,
    uint32_t argmax_slot,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1
) {
    id<MTLComputeCommandEncoder> enc = *io_enc;
    [m recordKvHighWater:(pos + 1u) forSlot:m.activeKvSlot];
    if (m.cfg.qwen4_hc_count > 0u && m.q4FinalHcNorm) {
        return encode_qwen4_single_token(
            io_cmd, io_enc, m, token_id, pos, compute_logits, compute_argmax, custom_embed, argmax_slot,
            mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1);
    }
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;

    if (custom_embed != NULL) {
        memcpy([m.bufX contents], custom_embed, (size_t)h * sizeof(float));
    } else {
        float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;
        encode_embed_lookup_single(enc, m, m.bufX, token_id, 1u, emb_scale);
    }

    if (c.ple_dim > 0u && m.pleModelProjW && m.bufPleCtx && m.bufPleTok) {
        if (m.pleTableBuf != nil && custom_embed == NULL) {
            encode_ple_table_lookup(enc, m, &token_id, 1u, m.bufPleTok);
        }
        PrismMetalQuantSpec pm_q = prism_decode_ple_quant_spec(m.pleModelProjW4);
        id<MTLBuffer> pm_in = m.bufX;
        if (prism_quant_spec_uses_wht(pm_q)) {
            encode_copy_wht_batch(enc, m.bufX, m.bufNorm, h, 1u, wht);
            pm_in = m.bufNorm;
        }
        uint32_t total_ple = c.num_layers * c.ple_dim;
        encode_gemv_quant_spec_off(enc, m, pm_in, 0u, m.pleModelProjW, m.pleModelProjS, nil, m.bufPleCtx, 0u, total_ple, h, c.group_size, pm_q, 0u);
        C_PleCombP pcp = { c.ple_dim, 1.0f / sqrtf((float)h), c.rms_norm_eps, c.num_layers };
        [enc setComputePipelineState:g_p_ple_combine];
        [enc setBuffer:m.bufPleCtx offset:0 atIndex:0];
        [enc setBuffer:m.bufPleTok offset:0 atIndex:1];
        [enc setBuffer:m.pleProjNorm offset:0 atIndex:2];
        [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(c.num_layers, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    int do_ple = (c.ple_dim > 0u && m.pleModelProjW && m.bufPleCtx && m.bufPleTok);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        PrismMetalLayerBuffers* lb = m.layers[l];
        int need_raw = 0, need_wht = 0;
        layer_in_norm_flags(lb, &need_raw, &need_wht);
        prism_qsa_adjust_in_norm_flags(lb, &need_raw, &need_wht);
        id<MTLBuffer> in_raw = m.bufNorm;
        id<MTLBuffer> in_wht = m.bufNorm;
        prepare_norm_dual(enc, m, m.bufX, lb.inputNorm, h, c.rms_norm_eps, wht, 1u, need_raw, need_wht, &in_raw, &in_wht);

        if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
            encode_full_attn_layer(enc, m, lb, in_raw, in_wht, pos, mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1);
        } else {
            encode_gdn_layer(enc, m, lb, in_raw, in_wht, pos);
        }
        if (encode_layer_mlp_and_moe(io_cmd, io_enc, m, lb, l, 1u, do_ple, m.bufPleCtx, m.bufPleGate, m.bufPleAct) != 0) {
            return -1;
        }
        enc = *io_enc;
    }

    if (compute_logits || compute_argmax) {
        uint32_t lm_wht = (m.lmHeadW && !m.lmHeadNoWht && prism_quant_spec_uses_wht(m.lmHeadQuant)) ? wht : 1u;
        encode_rmsnorm(enc, m.bufX, m.finalNorm, m.bufNorm, h, c.rms_norm_eps, lm_wht);
        encode_lm_head_projection(enc, m, m.bufNorm);

        if (c.final_logit_softcap > 0.0f) {
            uint32_t vs = c.vocab_size;
            float cap = c.final_logit_softcap;
            [enc setComputePipelineState:g_p_softcap];
            [enc setBuffer:m.bufLogits offset:0 atIndex:0];
            [enc setBytes:&vs length:sizeof(vs) atIndex:1];
            [enc setBytes:&cap length:sizeof(cap) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(vs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(vs < 256u ? vs : 256u, 1, 1)];
        }

        if (compute_argmax) {
            encode_argmax_f32_off(enc, m, m.bufLogits, 0u, argmax_slot, c.vocab_size);
        }
    }
    return 0;
}

static int encode_single_token(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    uint32_t token_id,
    uint32_t pos,
    int compute_logits,
    int compute_argmax,
    const float* custom_embed,
    uint32_t argmax_slot
) {
    return encode_single_token_mrope(
        io_cmd, io_enc, m, token_id, pos, compute_logits, compute_argmax, custom_embed, argmax_slot, pos, pos, pos, 0u, 0u);
}

static inline int prism_metal_abort_if_encode_error(
    PrismMetalGraphModel* m,
    id<MTLComputeCommandEncoder> enc
) {
    if (!m.encodeError) return 0;
    if (enc) [enc endEncoding];
    [m unlockModel];
    return 1;
}

int prism_metal_graph_forward_token(
    uint64_t model_handle,
    uint32_t token_id,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
) {
    if (model_handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        if (pos >= m.cfg.max_seq_len || token_id >= m.cfg.vocab_size || !prism_metal_ensure_kv_capacity(m, pos + 1u)) {
            [m unlockModel];
            return -1;
        }
        id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (encode_single_token(&cmd, &enc, m, token_id, pos, out_logits != NULL, out_argmax != NULL, NULL, 0u) != 0) {
            if (enc) [enc endEncoding];
            [m unlockModel];
            return -1;
        }
        if (prism_metal_abort_if_encode_error(m, enc)) return -1;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            if (out_logits) {
                memcpy(out_logits, [m.bufLogits contents], (size_t)m.cfg.vocab_size * sizeof(float));
            }
            if (out_argmax) {
                *out_argmax = *(const uint32_t*)[m.bufArgmax contents];
            }
        }
        [m unlockModel];
        return ok ? 0 : -1;
    }
}

int prism_metal_graph_forward_token_sampled(
    uint64_t model_handle,
    uint32_t token_id,
    uint32_t pos,
    const PrismMetalSampleParams* params,
    uint32_t* out_token,
    uint8_t* out_nan_flag
) {
    if (model_handle == 0 || !g_models || !params || !out_token) return -1;
    if (!g_p_sample_stage1 || !g_p_sample_stage2) return -1;
    if ((params->history_len > 0u && !params->history_tokens) ||
        (params->vocab_bitmask_words > 0u && !params->vocab_bitmask)) {
        return -1;
    }
    if (!isfinite(params->temperature) || params->temperature < 0.0f ||
        !isfinite(params->top_p) || !isfinite(params->min_p) ||
        !isfinite(params->repetition_penalty) || !isfinite(params->frequency_penalty)) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        if (pos >= m.cfg.max_seq_len || token_id >= m.cfg.vocab_size ||
            !prism_metal_ensure_kv_capacity(m, pos + 1u)) {
            [m unlockModel];
            return -1;
        }
        uint32_t max_mask_words = (m.cfg.vocab_size + 31u) / 32u;
        uint32_t eff_mask_words = (params->vocab_bitmask_words > max_mask_words)
            ? max_mask_words
            : params->vocab_bitmask_words;
        if (!ensure_sample_buffers_locked(m, params->history_len, eff_mask_words)) {
            [m unlockModel];
            return -1;
        }
        if (params->history_len > 0u) {
            memcpy([m.bufSampleHistory contents], params->history_tokens, (size_t)params->history_len * sizeof(uint32_t));
        }
        if (eff_mask_words > 0u) {
            memcpy([m.bufSampleMask contents], params->vocab_bitmask, (size_t)eff_mask_words * sizeof(uint32_t));
        }
        uint32_t* out_ptr = (uint32_t*)[m.bufSampleOut contents];
        out_ptr[0] = 0u;
        out_ptr[1] = 1u;

        id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (encode_single_token(&cmd, &enc, m, token_id, pos, 1, 0, NULL, 0u) != 0) {
            if (enc) [enc endEncoding];
            [m unlockModel];
            return -1;
        }
        encode_sample_logits(enc, m, m.bufLogits, 0u, params, eff_mask_words);
        if (prism_metal_abort_if_encode_error(m, enc)) return -1;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            *out_token = out_ptr[0];
            if (out_nan_flag) {
                *out_nan_flag = (out_ptr[1] != 0u) ? 1u : 0u;
            }
        }
        [m unlockModel];
        return ok ? 0 : -1;
    }
}

int prism_metal_graph_forward_embed_mrope(
    uint64_t model_handle,
    const float* embed,
    uint32_t pos,
    uint32_t mrope_t,
    uint32_t mrope_h,
    uint32_t mrope_w,
    uint32_t mrope_s0,
    uint32_t mrope_s1,
    float* out_logits,
    uint32_t* out_argmax
) {
    if (model_handle == 0 || !g_models || !embed) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        if (pos >= m.cfg.max_seq_len || !prism_metal_ensure_kv_capacity(m, pos + 1u)) {
            [m unlockModel];
            return -1;
        }
        id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (encode_single_token_mrope(
                &cmd, &enc, m, 0u, pos, out_logits != NULL, out_argmax != NULL, embed, 0u,
                mrope_t, mrope_h, mrope_w, mrope_s0, mrope_s1) != 0) {
            if (enc) [enc endEncoding];
            [m unlockModel];
            return -1;
        }
        if (prism_metal_abort_if_encode_error(m, enc)) return -1;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            if (out_logits) {
                memcpy(out_logits, [m.bufLogits contents], (size_t)m.cfg.vocab_size * sizeof(float));
            }
            if (out_argmax) {
                *out_argmax = *(const uint32_t*)[m.bufArgmax contents];
            }
        }
        [m unlockModel];
        return ok ? 0 : -1;
    }
}

int prism_metal_graph_forward_embed(
    uint64_t model_handle,
    const float* embed,
    uint32_t pos,
    float* out_logits,
    uint32_t* out_argmax
) {
    return prism_metal_graph_forward_embed_mrope(
        model_handle, embed, pos, pos, pos, pos, 0u, 0u, out_logits, out_argmax);
}

static int encode_prefill_chunk_ex(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    const uint32_t* token_ids,
    uint32_t batch_size,
    uint32_t start_pos,
    int compute_last_logits,
    int compute_last_argmax,
    int compute_last_hidden,
    const uint32_t* rerank_rope_pos,
    const uint32_t* rerank_doc_starts,
    uint32_t rerank_prefix_len,
    const float* ple_tok_batch,
    const uint64_t* tree_masks
);

static int can_use_batched_verify_tokens(PrismMetalGraphModel* m, uint32_t num_tokens) {
    if (num_tokens < 2u || m.cfg.ple_dim > 0u) {
        return 0;
    }
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.kvSourceLayer >= 0 || lb.slidingWindow > 0u || lb.hasQ4Ple) {
            return 0;
        }
        if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN && m.cfg.qwen4_hc_count == 0u) {
            return 0;
        }
    }
    return 1;
}

int prism_metal_graph_verify_tokens(
    uint64_t model_handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    uint32_t* out_argmaxes
) {
    if (model_handle == 0 || !g_models || !token_ids || !out_argmaxes || num_tokens == 0u || num_tokens > 8u) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        for (PrismMetalLayerBuffers* lb in m.layers) {
            if (lb.slidingWindow > 0u) {
                [m unlockModel];
                return -1;
            }
        }
        if ((num_tokens > 1u && prism_model_has_q4_ple(m)) ||
            start_pos > m.cfg.max_seq_len || num_tokens > m.cfg.max_seq_len - start_pos ||
            !prism_metal_ensure_kv_capacity(m, start_pos + num_tokens)) {
            [m unlockModel];
            return -1;
        }
        for (uint32_t i = 0u; i < num_tokens; ++i) {
            if (token_ids[i] >= m.cfg.vocab_size) {
                [m unlockModel];
                return -1;
            }
        }
        int use_batched = can_use_batched_verify_tokens(m, num_tokens);
        if (use_batched) {
            size_t need_elems = (size_t)num_tokens * (size_t)m.cfg.vocab_size;
            if (!m.bufVerifyLogits || m.verifyLogitsCap < need_elems) {
                m.bufVerifyLogits = [g_dev newBufferWithLength:need_elems * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
                if (!m.bufVerifyLogits) {
                    [m unlockModel];
                    return -1;
                }
                m.verifyLogitsCap = need_elems;
            }
        }
        id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (use_batched) {
            PrismMetalModelConfig c = m.cfg;
            uint32_t h = c.hidden_size;
            uint32_t wht = c.wht_block_size;
            if (encode_prefill_chunk_ex(&cmd, &enc, m, token_ids, num_tokens, start_pos, 0, 0, 0, NULL, NULL, 0u, NULL, NULL) != 0) {
                if (enc) [enc endEncoding];
                [m unlockModel];
                return -1;
            }

            uint32_t lm_wht = (m.lmHeadW && !m.lmHeadNoWht && prism_quant_spec_uses_wht(m.lmHeadQuant))
                ? adaptive_wht_block(h, wht)
                : 1u;
            if (c.qwen4_hc_count > 0u && m.q4FinalHcNorm) {
                encode_q4_hc_read_batch(
                    enc, m, m.q4FinalHcNorm, m.q4FinalHcDownF16, m.q4FinalHcUpF16,
                    nil, nil, m.bufNorm, lm_wht, 0u, 0, num_tokens);
            } else {
                C_NormParams np_f = { h, c.rms_norm_eps, lm_wht, 0u };
                [enc setComputePipelineState:g_p_rmsnorm];
                [enc setBuffer:m.bufX offset:0 atIndex:0];
                [enc setBuffer:m.finalNorm offset:0 atIndex:1];
                [enc setBuffer:m.bufNorm offset:0 atIndex:2];
                [enc setBytes:&np_f length:sizeof(np_f) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (m.lmHeadW) {
                uint32_t lm_gs = (m.lmHeadGroupSize > 0u) ? m.lmHeadGroupSize : c.group_size;
                encode_gemm_quant_batch_spec_off(
                    enc, m, m.bufNorm, 0u, m.lmHeadW, m.lmHeadS, nil, m.bufVerifyLogits, 0u,
                    c.vocab_size, h, lm_gs, m.lmHeadQuant, 0u, num_tokens);
            } else if (m.embedF16) {
                C_GemvQuantParams pf = { c.vocab_size, h, 0u, 0u, 0u, 0u, num_tokens, 0u, 0u };
                [enc setComputePipelineState:g_p_gemm_f16_batch];
                [enc setBuffer:m.bufNorm offset:0 atIndex:0];
                [enc setBuffer:m.embedF16 offset:0 atIndex:1];
                [enc setBuffer:m.bufVerifyLogits offset:0 atIndex:2];
                [enc setBytes:&pf length:sizeof(pf) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                m.encodeError = YES;
            }

            if (c.final_logit_softcap > 0.0f) {
                uint32_t total_v = num_tokens * c.vocab_size;
                float cap = c.final_logit_softcap;
                [enc setComputePipelineState:g_p_softcap];
                [enc setBuffer:m.bufVerifyLogits offset:0 atIndex:0];
                [enc setBytes:&total_v length:sizeof(total_v) atIndex:1];
                [enc setBytes:&cap length:sizeof(cap) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(total_v, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(total_v < 256u ? total_v : 256u, 1, 1)];
            }

            for (uint32_t i = 0u; i < num_tokens; ++i) {
                encode_argmax_f32_off(
                    enc, m, m.bufVerifyLogits, (NSUInteger)i * (NSUInteger)c.vocab_size * sizeof(float),
                    i, c.vocab_size);
            }
        } else {
            for (uint32_t i = 0u; i < num_tokens; ++i) {
                if (encode_single_token(&cmd, &enc, m, token_ids[i], start_pos + i, 0, 1, NULL, i) != 0) {
                    if (enc) [enc endEncoding];
                    [m unlockModel];
                    return -1;
                }
            }
        }
        if (prism_metal_abort_if_encode_error(m, enc)) return -1;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            memcpy(out_argmaxes, [m.bufArgmax contents], (size_t)num_tokens * sizeof(uint32_t));
        }
        [m unlockModel];
        return ok ? 0 : -1;
    }
}

int32_t prism_metal_graph_verify_tree_tokens(
    PrismMetalGraphHandle handle,
    const uint32_t* token_ids,
    const uint32_t* positions,
    const uint64_t* tree_masks,
    uint32_t num_tokens,
    uint32_t base_pos,
    uint32_t* out_argmaxes,
    float* out_logits
) {
    if (handle == 0 || !g_models || !token_ids || !positions || !tree_masks ||
        (!out_argmaxes && !out_logits) ||
        num_tokens == 0u || num_tokens > PRISM_MAX_TREE_VERIFY_TOKENS) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        if (m.cfg.qwen4_hc_count > 0u || m.cfg.ple_dim > 0u) {
            [m unlockModel];
            return -1;
        }
        for (PrismMetalLayerBuffers* lb in m.layers) {
            if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN || lb.slidingWindow > 0u) {
                [m unlockModel];
                return -1;
            }
        }
        if (base_pos > m.cfg.max_seq_len || num_tokens > m.cfg.max_seq_len - base_pos ||
            !prism_metal_ensure_kv_capacity(m, base_pos + num_tokens)) {
            [m unlockModel];
            return -1;
        }
        for (uint32_t i = 0u; i < num_tokens; ++i) {
            if (token_ids[i] >= m.cfg.vocab_size) {
                [m unlockModel];
                return -1;
            }
        }
        size_t need_elems = (size_t)num_tokens * (size_t)m.cfg.vocab_size;
        if (!m.bufVerifyLogits || m.verifyLogitsCap < need_elems) {
            m.bufVerifyLogits = [g_dev newBufferWithLength:need_elems * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
            if (!m.bufVerifyLogits) {
                [m unlockModel];
                return -1;
            }
            m.verifyLogitsCap = need_elems;
        }

        id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        PrismMetalModelConfig c = m.cfg;
        uint32_t h = c.hidden_size;
        uint32_t wht = c.wht_block_size;

        if (encode_prefill_chunk_ex(
                &cmd, &enc, m, token_ids, num_tokens, base_pos, 0, 0, 0,
                positions, NULL, 0u, NULL, tree_masks
            ) != 0) {
            if (enc) [enc endEncoding];
            [m unlockModel];
            return -1;
        }

        uint32_t lm_wht = (m.lmHeadW && !m.lmHeadNoWht && prism_quant_spec_uses_wht(m.lmHeadQuant))
            ? adaptive_wht_block(h, wht)
            : 1u;
        C_NormParams np_f = { h, c.rms_norm_eps, lm_wht, 0u };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:m.bufX offset:0 atIndex:0];
        [enc setBuffer:m.finalNorm offset:0 atIndex:1];
        [enc setBuffer:m.bufNorm offset:0 atIndex:2];
        [enc setBytes:&np_f length:sizeof(np_f) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (m.lmHeadW) {
            uint32_t lm_gs = (m.lmHeadGroupSize > 0u) ? m.lmHeadGroupSize : c.group_size;
            encode_gemm_quant_batch_spec_off(
                enc, m, m.bufNorm, 0u, m.lmHeadW, m.lmHeadS, nil, m.bufVerifyLogits, 0u,
                c.vocab_size, h, lm_gs, m.lmHeadQuant, 0u, num_tokens);
        } else if (m.embedF16) {
            C_GemvQuantParams pf = { c.vocab_size, h, 0u, 0u, 0u, 0u, num_tokens, 0u, 0u };
            [enc setComputePipelineState:g_p_gemm_f16_batch];
            [enc setBuffer:m.bufNorm offset:0 atIndex:0];
            [enc setBuffer:m.embedF16 offset:0 atIndex:1];
            [enc setBuffer:m.bufVerifyLogits offset:0 atIndex:2];
            [enc setBytes:&pf length:sizeof(pf) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.vocab_size + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            m.encodeError = YES;
        }

        if (c.final_logit_softcap > 0.0f) {
            uint32_t total_v = num_tokens * c.vocab_size;
            float cap = c.final_logit_softcap;
            [enc setComputePipelineState:g_p_softcap];
            [enc setBuffer:m.bufVerifyLogits offset:0 atIndex:0];
            [enc setBytes:&total_v length:sizeof(total_v) atIndex:1];
            [enc setBytes:&cap length:sizeof(cap) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total_v, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(total_v < 256u ? total_v : 256u, 1, 1)];
        }

        if (out_argmaxes != NULL) {
            for (uint32_t i = 0u; i < num_tokens; ++i) {
                encode_argmax_f32_off(
                    enc, m, m.bufVerifyLogits, (NSUInteger)i * (NSUInteger)c.vocab_size * sizeof(float),
                    i, c.vocab_size);
            }
        }

        if (prism_metal_abort_if_encode_error(m, enc)) return -1;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            if (out_argmaxes != NULL) {
                memcpy(out_argmaxes, [m.bufArgmax contents], (size_t)num_tokens * sizeof(uint32_t));
            }
            if (out_logits != NULL) {
                memcpy(out_logits, [m.bufVerifyLogits contents], need_elems * sizeof(float));
            }
        }
        [m unlockModel];
        return ok ? 0 : -1;
    }
}

int prism_metal_graph_shadow_capture(uint64_t model_handle) {
    if (model_handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        for (PrismMetalLayerBuffers* lb in m.layers) {
            if (lb.convState && lb.convSlotBytes > 0u) {
                NSUInteger len = (NSUInteger)lb.convSlotBytes;
                size_t off = (size_t)m.activeKvSlot * lb.convSlotBytes;
                if (off + lb.convSlotBytes > [lb.convState length]) {
                    [m unlockModel];
                    return -1;
                }
                if (!lb.convStateShadow || [lb.convStateShadow length] != len) {
                    lb.convStateShadow = [g_dev newBufferWithLength:len options:MTLResourceStorageModeShared];
                    if (!lb.convStateShadow) {
                        [m unlockModel];
                        return -1;
                    }
                }
                memcpy([lb.convStateShadow contents], (const uint8_t*)[lb.convState contents] + off, len);
            }
            if (lb.ssmState && lb.ssmSlotBytes > 0u) {
                NSUInteger len = (NSUInteger)lb.ssmSlotBytes;
                size_t off = (size_t)m.activeKvSlot * lb.ssmSlotBytes;
                if (off + lb.ssmSlotBytes > [lb.ssmState length]) {
                    [m unlockModel];
                    return -1;
                }
                if (!lb.ssmStateShadow || [lb.ssmStateShadow length] != len) {
                    lb.ssmStateShadow = [g_dev newBufferWithLength:len options:MTLResourceStorageModeShared];
                    if (!lb.ssmStateShadow) {
                        [m unlockModel];
                        return -1;
                    }
                }
                memcpy([lb.ssmStateShadow contents], (const uint8_t*)[lb.ssmState contents] + off, len);
            }
            if (lb.hasQ4Ple && lb.q4PleConvRing && lb.q4PleSlotRingBytes > 0u) {
                NSUInteger len = (NSUInteger)lb.q4PleSlotRingBytes;
                size_t off = (size_t)m.activeKvSlot * lb.q4PleSlotRingBytes;
                if (off + lb.q4PleSlotRingBytes > [lb.q4PleConvRing length]) {
                    [m unlockModel];
                    return -1;
                }
                if (!lb.q4PleConvRingShadow || [lb.q4PleConvRingShadow length] != len) {
                    lb.q4PleConvRingShadow = [g_dev newBufferWithLength:len options:MTLResourceStorageModeShared];
                    if (!lb.q4PleConvRingShadow) {
                        [m unlockModel];
                        return -1;
                    }
                }
                memcpy([lb.q4PleConvRingShadow contents], (const uint8_t*)[lb.q4PleConvRing contents] + off, len);
                lb.q4PleConvCursorShadow = [lb q4PleConvCursorForSlot:m.activeKvSlot];
                lb.q4PleNeedsResetShadow = [lb q4PleNeedsResetForSlot:m.activeKvSlot];
                lb.q4PleNextPosShadow = [lb q4PleNextPosForSlot:m.activeKvSlot];
            }
            if (prism_qsa_shadow_capture_locked(lb, m.activeKvSlot) != 0) {
                [m unlockModel];
                return -1;
            }
        }
        m.shadowCaptured = YES;
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_shadow_rollback(uint64_t model_handle) {
    if (model_handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (!m.shadowCaptured) {
            [m unlockModel];
            return -1;
        }
        for (PrismMetalLayerBuffers* lb in m.layers) {
            if (lb.convState && lb.convSlotBytes > 0u) {
                size_t off = (size_t)m.activeKvSlot * lb.convSlotBytes;
                if (!lb.convStateShadow || [lb.convStateShadow length] != (NSUInteger)lb.convSlotBytes ||
                    off + lb.convSlotBytes > [lb.convState length]) {
                    [m unlockModel];
                    return -1;
                }
                memcpy((uint8_t*)[lb.convState contents] + off, [lb.convStateShadow contents], lb.convSlotBytes);
            }
            if (lb.ssmState && lb.ssmSlotBytes > 0u) {
                size_t off = (size_t)m.activeKvSlot * lb.ssmSlotBytes;
                if (!lb.ssmStateShadow || [lb.ssmStateShadow length] != (NSUInteger)lb.ssmSlotBytes ||
                    off + lb.ssmSlotBytes > [lb.ssmState length]) {
                    [m unlockModel];
                    return -1;
                }
                memcpy((uint8_t*)[lb.ssmState contents] + off, [lb.ssmStateShadow contents], lb.ssmSlotBytes);
            }
            if (lb.hasQ4Ple && lb.q4PleConvRing && lb.q4PleSlotRingBytes > 0u) {
                size_t off = (size_t)m.activeKvSlot * lb.q4PleSlotRingBytes;
                if (!lb.q4PleConvRingShadow || [lb.q4PleConvRingShadow length] != (NSUInteger)lb.q4PleSlotRingBytes ||
                    off + lb.q4PleSlotRingBytes > [lb.q4PleConvRing length]) {
                    [m unlockModel];
                    return -1;
                }
                memcpy((uint8_t*)[lb.q4PleConvRing contents] + off, [lb.q4PleConvRingShadow contents], lb.q4PleSlotRingBytes);
                [lb setQ4PleConvCursor:lb.q4PleConvCursorShadow forSlot:m.activeKvSlot];
                [lb setQ4PleNeedsReset:lb.q4PleNeedsResetShadow forSlot:m.activeKvSlot];
                [lb setQ4PleNextPos:lb.q4PleNextPosShadow forSlot:m.activeKvSlot];
            }
            if (prism_qsa_shadow_rollback_locked(lb, m.activeKvSlot) != 0) {
                [m unlockModel];
                return -1;
            }
        }
        [m unlockModel];
        return 0;
    }
}

static int encode_qwen4_prefill_chunk(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    const uint32_t* token_ids,
    uint32_t batch_size,
    uint32_t start_pos,
    int compute_last_logits,
    int compute_last_argmax,
    const float* q4_ple_batch
) {
    if ((batch_size > 1u && prism_model_has_q4_ple(m) && q4_ple_batch == NULL) ||
        !ensure_qwen4_batch_buffers_locked(m, batch_size)) {
        fprintf(stderr, "[prism_hal_metal] encode_qwen4_prefill_chunk: batch buffers failed (B=%u, has_ple=%d)\n",
                batch_size, prism_model_has_q4_ple(m));
        return -1;
    }
    uint32_t q4_ple_row_elems = (q4_ple_batch != NULL) ? prism_q4_ple_total_embed_dim(m) : 0u;
    if (q4_ple_batch != NULL && q4_ple_row_elems == 0u) {
        fprintf(stderr, "[prism_hal_metal] encode_qwen4_prefill_chunk: q4_ple_row_elems == 0\n");
        return -1;
    }
    if (q4_ple_batch != NULL && !prism_ensure_q4_ple_batch_buffers_locked(m, batch_size, q4_ple_row_elems)) {
        fprintf(stderr, "[prism_hal_metal] encode_qwen4_prefill_chunk: ensure_q4_ple_batch_buffers failed (B=%u, elems=%u)\n",
                batch_size, q4_ple_row_elems);
        return -1;
    }
    id<MTLComputeCommandEncoder> enc = *io_enc;
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t hc = c.qwen4_hc_count;
    uint32_t wht = c.wht_block_size;
    size_t h_bytes = (size_t)h * sizeof(float);

    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;
    encode_embed_lookup_batch(enc, m, m.bufHcStreams, token_ids, batch_size, hc, emb_scale);

    int hc_pre_normed = 0;
    uint32_t q4_ple_col_off = 0u;
    size_t q4_ple_buf_off_elems = 0u;
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        PrismMetalLayerBuffers* lb = m.layers[l];
        id<MTLBuffer> q4_ple_src = lb.q4PleEmbed ? lb.q4PleEmbed : m.bufQ4PleEmbed;
        if (lb.hasQ4Ple && lb.q4PleKeyW && lb.q4PleValW && (q4_ple_batch != NULL || q4_ple_src)) {
            uint32_t pe = lb.q4PleEmbedDim;
            PrismMetalQuantSpec pqk = { lb.q4PleKeyW4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u };
            PrismMetalQuantSpec pqv = { lb.q4PleValW4 ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8, 0u };
            int need_ple_wht = prism_quant_spec_uses_wht(pqk) || prism_quant_spec_uses_wht(pqv);
            id<MTLBuffer> key_buf = m.bufQ4PleKey;
            id<MTLBuffer> val_buf = m.bufQ4PleVal;
            size_t key_tok_stride = 0u;
            size_t val_tok_stride = 0u;
            if (q4_ple_batch != NULL) {
                size_t layer_emb_off_elems = q4_ple_buf_off_elems;
                NSUInteger layer_emb_off_bytes = (NSUInteger)(layer_emb_off_elems * sizeof(float));
                float* dst_emb = ((float*)[m.bufQ4PleBatchEmbed contents]) + layer_emb_off_elems;
                if (q4_ple_col_off == 0u && q4_ple_row_elems == pe) {
                    memcpy(dst_emb, q4_ple_batch, (size_t)batch_size * pe * sizeof(float));
                } else {
                    for (uint32_t t = 0u; t < batch_size; ++t) {
                        memcpy(
                            dst_emb + (size_t)t * pe,
                            q4_ple_batch + (size_t)t * q4_ple_row_elems + q4_ple_col_off,
                            (size_t)pe * sizeof(float)
                        );
                    }
                }
                q4_ple_col_off += pe;
                q4_ple_buf_off_elems += ((size_t)batch_size * (size_t)pe + 3u) & ~(size_t)3u;
                if (need_ple_wht) {
                    prism_encode_copy_wht_batch_off(
                        enc, m.bufQ4PleBatchEmbed, layer_emb_off_bytes,
                        m.bufQ4PleBatchWht, 0u, pe, batch_size, wht);
                }
                id<MTLBuffer> ple_key_in = prism_quant_spec_uses_wht(pqk) ? m.bufQ4PleBatchWht : m.bufQ4PleBatchEmbed;
                id<MTLBuffer> ple_val_in = prism_quant_spec_uses_wht(pqv) ? m.bufQ4PleBatchWht : m.bufQ4PleBatchEmbed;
                NSUInteger ple_key_off = prism_quant_spec_uses_wht(pqk) ? 0u : layer_emb_off_bytes;
                NSUInteger ple_val_off = prism_quant_spec_uses_wht(pqv) ? 0u : layer_emb_off_bytes;
                encode_gemm_quant_batch_spec_off(enc, m, ple_key_in, ple_key_off, lb.q4PleKeyW, lb.q4PleKeyS, nil, m.bufQ4PleBatchKey, 0u, hc * h, pe, c.group_size, pqk, 0u, batch_size);
                encode_gemm_quant_batch_spec_off(enc, m, ple_val_in, ple_val_off, lb.q4PleValW, lb.q4PleValS, nil, m.bufQ4PleBatchVal, 0u, h, pe, c.group_size, pqv, 0u, batch_size);
                key_buf = m.bufQ4PleBatchKey;
                val_buf = m.bufQ4PleBatchVal;
                key_tok_stride = (size_t)hc * h_bytes;
                val_tok_stride = h_bytes;
            } else {
                if (need_ple_wht) {
                    encode_copy_wht_batch(enc, q4_ple_src, m.bufNorm, pe, 1u, wht);
                }
                id<MTLBuffer> ple_key_in = prism_quant_spec_uses_wht(pqk) ? m.bufNorm : q4_ple_src;
                id<MTLBuffer> ple_val_in = prism_quant_spec_uses_wht(pqv) ? m.bufNorm : q4_ple_src;
                encode_gemm_quant_batch_spec_off(enc, m, ple_key_in, 0u, lb.q4PleKeyW, lb.q4PleKeyS, nil, m.bufQ4PleKey, 0u, hc * h, pe, c.group_size, pqk, 0u, 1u);
                encode_gemm_quant_batch_spec_off(enc, m, ple_val_in, 0u, lb.q4PleValW, lb.q4PleValS, nil, m.bufQ4PleVal, 0u, h, pe, c.group_size, pqv, 0u, 1u);
            }
            uint32_t q4_slot = m.activeKvSlot;
            NSUInteger q4_ring_off = (NSUInteger)((size_t)q4_slot * lb.q4PleSlotRingBytes);
            for (uint32_t t = 0u; t < batch_size; ++t) {
                uint32_t pos = start_pos + t;
                uint32_t reset_state = (pos == 0u || [lb q4PleNeedsResetForSlot:q4_slot] || pos != [lb q4PleNextPosForSlot:q4_slot]) ? 1u : 0u;
                uint32_t cur = (lb.q4PleStateLen > 0u)
                    ? (reset_state ? 0u : ([lb q4PleConvCursorForSlot:q4_slot] % lb.q4PleStateLen))
                    : 0u;
                C_Q4PleP pp = { hc, h, lb.q4PleConvKernel, lb.q4PleConvDilation, lb.q4PleStateLen, cur, c.rms_norm_eps, reset_state };
                [enc setComputePipelineState:g_p_q4_ple];
                [enc setBuffer:key_buf offset:(NSUInteger)((size_t)t * key_tok_stride) atIndex:0];
                [enc setBuffer:val_buf offset:(NSUInteger)((size_t)t * val_tok_stride) atIndex:1];
                [enc setBuffer:lb.q4PleNormKey offset:0 atIndex:2];
                [enc setBuffer:lb.q4PleNormQuery offset:0 atIndex:3];
                [enc setBuffer:lb.q4PleNormConv offset:0 atIndex:4];
                [enc setBuffer:lb.q4PleConvW offset:0 atIndex:5];
                [enc setBuffer:lb.q4PleConvRing offset:q4_ring_off atIndex:6];
                [enc setBuffer:m.bufHcStreams offset:(NSUInteger)t * (NSUInteger)hc * h_bytes atIndex:7];
                [enc setBytes:&pp length:sizeof(pp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [lb setQ4PleConvCursor:(lb.q4PleStateLen > 0u ? ((cur + 1u) % lb.q4PleStateLen) : 0u) forSlot:q4_slot];
                [lb setQ4PleNeedsReset:NO forSlot:q4_slot];
                [lb setQ4PleNextPos:(pos + 1u) forSlot:q4_slot];
            }
            hc_pre_normed = 0;
        }

        int need_raw = 0, need_wht = 0;
        layer_in_norm_flags(lb, &need_raw, &need_wht);
        prism_qsa_adjust_in_norm_flags(lb, &need_raw, &need_wht);
        id<MTLBuffer> attn_raw = m.bufNorm;
        id<MTLBuffer> attn_wht = m.bufNorm;
        if (need_raw && need_wht && adaptive_wht_block(h, wht) > 1u && m.bufNormWht) {
            encode_q4_hc_read_batch(
                enc, m, lb.q4AttnHcNorm, lb.q4AttnHcDownF16, lb.q4AttnHcUpF16, lb.q4AttnHcInjF16,
                m.bufNorm, m.bufNormWht, wht, 1u, hc_pre_normed, batch_size);
            attn_wht = m.bufNormWht;
        } else {
            encode_q4_hc_read_batch(
                enc, m, lb.q4AttnHcNorm, lb.q4AttnHcDownF16, lb.q4AttnHcUpF16, lb.q4AttnHcInjF16,
                nil, m.bufNorm, need_wht ? wht : 1u, 0u, hc_pre_normed, batch_size);
        }

        if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
            uint32_t l_kv_heads = lb.numKvHeads;
            uint32_t l_head_dim = lb.headDim;
            uint32_t q_dim = c.num_q_heads * l_head_dim;
            uint32_t kv_dim = l_kv_heads * l_head_dim;
            uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            id<MTLBuffer> q_dst = c.attn_output_gate ? m.bufQRaw : m.bufQ;
            id<MTLBuffer> q_buf_used = m.bufQ;
            id<MTLBuffer> k_buf_used = m.bufK;
            id<MTLBuffer> v_buf_used = m.bufV;
            size_t k_off_used = 0u, v_off_used = 0u;
            uint32_t q_stride = 0u, kv_stride = 0u;
            int is_kv_shared = (lb.kvSourceLayer >= 0);

            if (!is_kv_shared && lb.qkvFused && m.bufQkvAll) {
                uint32_t total_qkv = q_out_dim + 2u * kv_dim;
                id<MTLBuffer> qkv_in = prism_quant_spec_uses_wht(lb.qkvFusedQuant) ? attn_wht : attn_raw;
                encode_gemm_quant_batch_spec_off(enc, m, qkv_in, 0u, lb.qkvW, lb.qkvS, lb.qkvB, m.bufQkvAll, 0u, total_qkv, h, c.group_size, lb.qkvFusedQuant, 0u, batch_size);
                if (c.attn_output_gate) {
                    C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, total_qkv };
                    [enc setComputePipelineState:g_p_split_q_gate];
                    [enc setBuffer:m.bufQkvAll offset:0 atIndex:0];
                    [enc setBuffer:m.bufQ offset:0 atIndex:1];
                    [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(q_dim, batch_size, 1)
                        threadsPerThreadgroup:MTLSizeMake(q_dim < 64u ? q_dim : 64u, batch_size < 4u ? batch_size : 4u, 1)];
                } else {
                    q_buf_used = m.bufQkvAll;
                    q_stride = total_qkv;
                }
                k_buf_used = m.bufQkvAll;
                k_off_used = (size_t)q_out_dim * sizeof(float);
                v_buf_used = m.bufQkvAll;
                v_off_used = (size_t)(q_out_dim + kv_dim) * sizeof(float);
                kv_stride = total_qkv;
            } else {
                PrismMetalQuantSpec sq = lb.slotQuants.slots[SLOT_Q];
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sq) ? attn_wht : attn_raw, 0u, lb.qW, lb.qS, lb.qB, q_dst, 0u, q_out_dim, h, c.group_size, sq, 0u, batch_size);
                if (c.attn_output_gate) {
                    C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, 0u };
                    [enc setComputePipelineState:g_p_split_q_gate];
                    [enc setBuffer:m.bufQRaw offset:0 atIndex:0];
                    [enc setBuffer:m.bufQ offset:0 atIndex:1];
                    [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(q_dim, batch_size, 1)
                        threadsPerThreadgroup:MTLSizeMake(q_dim < 64u ? q_dim : 64u, batch_size < 4u ? batch_size : 4u, 1)];
                }
                if (!is_kv_shared) {
                    PrismMetalQuantSpec sk = lb.slotQuants.slots[SLOT_K];
                    PrismMetalQuantSpec sv = lb.slotQuants.slots[SLOT_V];
                    encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sk) ? attn_wht : attn_raw, 0u, lb.kW, lb.kS, lb.kB, m.bufK, 0u, kv_dim, h, c.group_size, sk, 0u, batch_size);
                    encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sv) ? attn_wht : attn_raw, 0u, lb.vW, lb.vS, lb.vB, m.bufV, 0u, kv_dim, h, c.group_size, sv, 0u, batch_size);
                }
            }

            PrismMetalLayerBuffers* kv_lb = is_kv_shared ? m.layers[(uint32_t)lb.kvSourceLayer] : lb;
            encode_rope_kv_with_inv_freq(
                enc, m, lb, kv_lb, q_buf_used, k_buf_used, k_off_used, v_buf_used, v_off_used,
                start_pos, q_stride, kv_stride, NULL, batch_size,
                0u, 0u, 0u, 0u, 0u);

            float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
            uint32_t has_sinks = (lb.attnSinks != nil) ? 1u : 0u;
            int can_flash = (l_head_dim == 64u || l_head_dim == 128u || l_head_dim == 256u || l_head_dim == 512u) && (batch_size >= 16u);
            if (lb.hasQsa) {
                if (prism_qsa_encode_attention(enc, m, lb, kv_lb, attn_raw, attn_wht, q_buf_used, q_stride, start_pos, batch_size) != 0) {
                    fprintf(stderr, "[prism_hal_metal] encode_qwen4_prefill_chunk: prism_qsa_encode_attention failed at layer %u\n", l);
                    return -1;
                }
            } else if (can_flash) {
                C_FlashAttnParams fap = {
                    c.num_q_heads, l_kv_heads, l_head_dim, start_pos, batch_size,
                    0u, lb.slidingWindow, q_stride, 0u,
                    attn_scale, c.attn_logit_softcap, kv_lb.kvCap,
                    m.kvDtype, m.activeKvSlot * kv_lb.kvCap, has_sinks
                };
                [enc setComputePipelineState:g_p_flash_attn];
                [enc setBuffer:q_buf_used offset:0 atIndex:0];
                [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
                [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
                [enc setBuffer:m.bufAttn offset:0 atIndex:3];
                [enc setBuffer:m.dummyBias offset:0 atIndex:4];
                [enc setBytes:&fap length:sizeof(fap) atIndex:5];
                [enc setBuffer:kv_lb.kScale offset:0 atIndex:6];
                [enc setBuffer:kv_lb.vScale offset:0 atIndex:7];
                [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:8];
                uint32_t d_tiles = (l_head_dim + 127u) / 128u;
                [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, (batch_size + 31u) / 32u, d_tiles)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                C_AttnParams ap = {
                    c.num_q_heads, l_kv_heads, l_head_dim, start_pos + 1u, c.max_seq_len,
                    lb.slidingWindow, attn_scale, c.attn_logit_softcap, q_stride, kv_lb.kvCap, 1u,
                    m.kvDtype, m.activeKvSlot * kv_lb.kvCap, 0u, 0u, has_sinks
                };
                [enc setComputePipelineState:g_p_attn];
                [enc setBuffer:q_buf_used offset:0 atIndex:0];
                [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
                [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
                [enc setBuffer:m.bufAttn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBuffer:kv_lb.kScale offset:0 atIndex:5];
                [enc setBuffer:kv_lb.vScale offset:0 atIndex:6];
                [enc setBuffer:m.dummyBias offset:0 atIndex:7];
                [enc setBuffer:m.dummyBias offset:0 atIndex:8];
                [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, batch_size, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            PrismMetalQuantSpec so = lb.slotQuants.slots[SLOT_O];
            int o_wht_on = prism_quant_spec_uses_wht(so);
            uint32_t o_blk = o_wht_on ? adaptive_wht_block(q_dim, wht) : 1u;
            if (c.attn_output_gate) {
                uint32_t total_q = batch_size * q_dim;
                uint32_t fused_wht = (o_blk == 128u && (total_q & 127u) == 0u) ? 128u : 1u;
                [enc setComputePipelineState:g_p_mul_sigmoid];
                [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                [enc setBuffer:m.bufAttnGate offset:0 atIndex:1];
                [enc setBytes:&total_q length:sizeof(total_q) atIndex:2];
                [enc setBytes:&fused_wht length:sizeof(fused_wht) atIndex:3];
                if (fused_wht == 128u) {
                    [enc dispatchThreadgroups:MTLSizeMake(total_q / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    uint32_t tg = 128u;
                    [enc dispatchThreadgroups:MTLSizeMake((total_q + tg - 1u) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
                if (o_wht_on && fused_wht != 128u && o_blk > 1u) {
                    uint32_t n_blks = total_q / o_blk;
                    uint32_t tg = o_blk >= 64u ? 64u : 32u;
                    [enc setComputePipelineState:g_p_wht];
                    [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                    [enc setBytes:&total_q length:sizeof(total_q) atIndex:1];
                    [enc setBytes:&o_blk length:sizeof(o_blk) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
            } else if (o_wht_on && o_blk > 1u) {
                uint32_t total_n = batch_size * q_dim;
                uint32_t n_blks = total_n / o_blk;
                uint32_t tg = o_blk >= 64u ? 64u : 32u;
                [enc setComputePipelineState:g_p_wht];
                [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
                [enc setBytes:&o_blk length:sizeof(o_blk) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
            if (lb.attnPostNorm) {
                encode_gemm_quant_batch_spec_off(enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufNorm, 0u, h, q_dim, c.group_size, so, 0u, batch_size);
                C_NormParams np_post = { h, c.rms_norm_eps, 1u, 0u };
                [enc setComputePipelineState:g_p_rmsnorm];
                [enc setBuffer:m.bufNorm offset:0 atIndex:0];
                [enc setBuffer:lb.attnPostNorm offset:0 atIndex:1];
                [enc setBuffer:m.bufX offset:0 atIndex:2];
                [enc setBytes:&np_post length:sizeof(np_post) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_gemm_quant_batch_spec_off(enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufX, 0u, h, q_dim, c.group_size, so, 0u, batch_size);
            }
        } else {
            uint32_t key_dim = c.gdn_num_k_heads * c.gdn_k_head_dim;
            uint32_t value_dim = c.gdn_num_v_heads * c.gdn_v_head_dim;
            uint32_t conv_dim = 2u * key_dim + value_dim;
            id<MTLBuffer> qkv_buf = m.bufGdnQkv;
            id<MTLBuffer> z_buf = m.bufGdnZ;
            id<MTLBuffer> a_buf = m.bufGdnA;
            id<MTLBuffer> b_buf = m.bufGdnB;
            size_t z_off = 0u, a_off = 0u, b_off = 0u;
            uint32_t row_stride = 0u;

            if (lb.gdnFused && m.bufGdnAll) {
                uint32_t all_dim = conv_dim + value_dim + 2u * c.gdn_num_v_heads;
                id<MTLBuffer> gin = prism_quant_spec_uses_wht(lb.gdnFusedQuant) ? attn_wht : attn_raw;
                encode_gemm_quant_batch_spec_off(enc, m, gin, 0u, lb.gdnInAllW, lb.gdnInAllS, nil, m.bufGdnAll, 0u, all_dim, h, c.group_size, lb.gdnFusedQuant, 0u, batch_size);
                qkv_buf = m.bufGdnAll;
                z_buf = m.bufGdnAll;
                z_off = (size_t)conv_dim * sizeof(float);
                a_buf = m.bufGdnAll;
                a_off = (size_t)(conv_dim + value_dim) * sizeof(float);
                b_buf = m.bufGdnAll;
                b_off = (size_t)(conv_dim + value_dim + c.gdn_num_v_heads) * sizeof(float);
                row_stride = all_dim;
            } else {
                PrismMetalQuantSpec sqkv = lb.slotQuants.slots[SLOT_GDN_QKV];
                PrismMetalQuantSpec sz = lb.slotQuants.slots[SLOT_GDN_Z];
                PrismMetalQuantSpec sa = lb.slotQuants.slots[SLOT_GDN_A];
                PrismMetalQuantSpec sb = lb.slotQuants.slots[SLOT_GDN_B];
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sqkv) ? attn_wht : attn_raw, 0u, lb.gdnInQkvW, lb.gdnInQkvS, nil, m.bufGdnQkv, 0u, conv_dim, h, c.group_size, sqkv, 0u, batch_size);
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sz) ? attn_wht : attn_raw, 0u, lb.gdnInZW, lb.gdnInZS, nil, m.bufGdnZ, 0u, value_dim, h, c.group_size, sz, 0u, batch_size);
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sa) ? attn_wht : attn_raw, 0u, lb.gdnInAW, lb.gdnInAS, nil, m.bufGdnA, 0u, c.gdn_num_v_heads, h, c.group_size, sa, 0u, batch_size);
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sb) ? attn_wht : attn_raw, 0u, lb.gdnInBW, lb.gdnInBS, nil, m.bufGdnB, 0u, c.gdn_num_v_heads, h, c.group_size, sb, 0u, batch_size);
            }

            NSUInteger conv_slot_off = (NSUInteger)((size_t)m.activeKvSlot * lb.convSlotBytes);
            NSUInteger ssm_slot_off = (NSUInteger)((size_t)m.activeKvSlot * lb.ssmSlotBytes);
            uint32_t reset_state = (start_pos == 0u) ? 1u : 0u;
            C_GdnConvParams cp = { conv_dim, c.gdn_conv_kernel, reset_state, batch_size, row_stride };
            [enc setComputePipelineState:g_p_gdn_conv];
            [enc setBuffer:qkv_buf offset:0 atIndex:0];
            [enc setBuffer:lb.gdnConv1dW offset:0 atIndex:1];
            [enc setBuffer:lb.convState offset:conv_slot_off atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(conv_dim < 256u ? conv_dim : 256u, 1, 1)];

            uint32_t gdn_flags = reset_state | ((c.attn_flags & 64u) ? 2u : 0u);
            C_GdnRecurParams rp = {
                c.gdn_num_k_heads, c.gdn_k_head_dim, c.gdn_num_v_heads, c.gdn_v_head_dim,
                key_dim, gdn_flags, batch_size, row_stride, row_stride
            };
            if (batch_size >= 8u && c.gdn_k_head_dim == 128u && c.gdn_v_head_dim == 128u) {
                [enc setComputePipelineState:g_p_gdn_chunk];
                [enc setBuffer:qkv_buf offset:0 atIndex:0];
                [enc setBuffer:a_buf offset:a_off atIndex:1];
                [enc setBuffer:b_buf offset:b_off atIndex:2];
                [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
                [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
                [enc setBuffer:lb.ssmState offset:ssm_slot_off atIndex:5];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (batch_size == 1u && c.gdn_k_head_dim <= 128u && g_p_gdn_recur_decode != nil) {
                uint32_t v_tiles = (c.gdn_v_head_dim + 31u) / 32u;
                [enc setComputePipelineState:g_p_gdn_recur_decode];
                [enc setBuffer:qkv_buf offset:0 atIndex:0];
                [enc setBuffer:a_buf offset:a_off atIndex:1];
                [enc setBuffer:b_buf offset:b_off atIndex:2];
                [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
                [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
                [enc setBuffer:lb.ssmState offset:ssm_slot_off atIndex:5];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                uint32_t v_tiles = (c.gdn_v_head_dim + 31u) / 32u;
                [enc setComputePipelineState:g_p_gdn_recur];
                [enc setBuffer:qkv_buf offset:0 atIndex:0];
                [enc setBuffer:a_buf offset:a_off atIndex:1];
                [enc setBuffer:b_buf offset:b_off atIndex:2];
                [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
                [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
                [enc setBuffer:lb.ssmState offset:ssm_slot_off atIndex:5];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            PrismMetalQuantSpec sout = lb.slotQuants.slots[SLOT_GDN_OUT];
            int out_wht_on = prism_quant_spec_uses_wht(sout);
            uint32_t out_blk = out_wht_on ? adaptive_wht_block(value_dim, wht) : 1u;
            uint32_t fused_wht = (c.gdn_v_head_dim == 128u && out_blk == 128u) ? 128u : 1u;
            uint32_t gate_sig = (c.attn_flags & 8u) ? 1u : 0u;
            C_GdnNormParams gnp = { c.gdn_num_v_heads, c.gdn_v_head_dim, c.rms_norm_eps, fused_wht, row_stride, gate_sig };
            [enc setComputePipelineState:g_p_gdn_norm];
            [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
            [enc setBuffer:z_buf offset:z_off atIndex:1];
            [enc setBuffer:lb.gdnNormW offset:0 atIndex:2];
            [enc setBytes:&gnp length:sizeof(gnp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (out_wht_on && fused_wht != 128u && out_blk > 1u) {
                uint32_t total_n = batch_size * value_dim;
                uint32_t n_blks = total_n / out_blk;
                uint32_t tg = out_blk >= 64u ? 64u : 32u;
                [enc setComputePipelineState:g_p_wht];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
                [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
                [enc setBytes:&out_blk length:sizeof(out_blk) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
            encode_gemm_quant_batch_spec_off(enc, m, m.bufGdnOut, 0u, lb.gdnOutW, lb.gdnOutS, nil, m.bufX, 0u, h, value_dim, c.group_size, sout, 0u, batch_size);
        }

        C_Q4HcP inj_attn_p = { hc, h, c.qwen4_hc_lowrank, c.rms_norm_eps, 0u, 1u, 0u };
        [enc setComputePipelineState:g_p_q4_hc_inj_norm_batch];
        [enc setBuffer:m.bufX offset:0 atIndex:0];
        [enc setBuffer:m.dummyBias offset:0 atIndex:1];
        [enc setBuffer:m.dummyBias offset:0 atIndex:2];
        [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
        [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
        [enc setBuffer:lb.q4MlpHcNorm offset:0 atIndex:5];
        [enc setBuffer:m.bufHcNormed offset:0 atIndex:6];
        [enc setBytes:&inj_attn_p length:sizeof(inj_attn_p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(hc, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        int has_dense = (lb.moeHasDenseMlp != 0u);
        int has_moe = (c.moe_num_experts > 0u && (lb.moeGateUpW != nil || lb.moeExternalTiered != 0u));
        int mlp_wht = (has_dense && (prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_GATE]) || prism_quant_spec_uses_wht(lb.slotQuants.slots[SLOT_UP])))
            || (has_moe && prism_quant_spec_uses_wht(lb.moeGuQuant));
        encode_q4_hc_read_batch(
            enc, m, lb.q4MlpHcNorm, lb.q4MlpHcDownF16, lb.q4MlpHcUpF16, lb.q4MlpHcInjF16,
            m.bufX, m.bufNorm, mlp_wht ? wht : 1u, 1u, 1, batch_size);

        if (has_dense && !(has_moe && lb.moeExternalTiered != 0u)) {
            encode_dense_mlp_stage(
                enc, m, lb, m.bufX, m.bufNorm, has_moe ? m.bufMoeH1 : m.bufMoeOut, 0u, batch_size);
        }
        if (has_moe) {
            id<MTLBuffer> moe_in = prism_quant_spec_uses_wht(lb.moeGuQuant) ? m.bufNorm : m.bufX;
            uint32_t eff_act = effective_mlp_act_kind(c);
            int has_phase2c_bias = (lb.moeRouterLinearBias != nil || lb.moeGateBias != nil ||
                lb.moeUpBias != nil || lb.moeDownBias != nil);
            int can_grouped = (lb.moeExternalTiered == 0u) && !has_phase2c_bias &&
                can_encode_grouped_moe(m, lb, batch_size, has_dense, 0);

            if (lb.moeExternalTiered != 0u) {
                if (!prism_ext_moe_ensure_batch_buffers_locked(m, batch_size)) {
                    if (*io_enc) { [*io_enc endEncoding]; *io_enc = nil; }
                    *io_cmd = nil;
                    return -1;
                }
                if (batch_size == 1u) {
                    encode_sparse_moe_router_dispatch(enc, m, lb, m.bufX, 0u);
                } else {
                    if (!g_p_moe_router_gemm_f16 || !g_p_sparse_moe_router_batch) {
                        if (*io_enc) { [*io_enc endEncoding]; *io_enc = nil; }
                        *io_cmd = nil;
                        return -1;
                    }
                    C_MoeRouterGemmP rgp = { c.moe_num_experts, h, batch_size, 0u };
                    [enc setComputePipelineState:g_p_moe_router_gemm_f16];
                    [enc setBuffer:m.bufX offset:0 atIndex:0];
                    [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
                    [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
                    [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, (batch_size + 7u) / 8u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    encode_add_router_linear_bias(enc, lb, m.bufMoeRouterLogits, c.moe_num_experts, batch_size);
                    uint32_t eff_mode = (c.moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX) ? c.moe_mode : PRISM_METAL_MOE_SPARSE_SOFTMAX;
                    C_SparseRouterP rp = {
                        c.moe_num_experts, c.moe_top_k, eff_mode,
                        lb.moeRouterBias ? 1u : 0u, (c.attn_flags & 32u) ? 1u : 0u, lb.moePerExpertScale ? 1u : 0u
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
                int has_la = encode_ext_moe_lookahead_router_if_enabled(enc, m, lb, m.bufX, batch_size);
                if (exec_external_tiered_moe_with_overlap(
                        io_cmd, io_enc, m, lb, l, moe_in, m.bufMoeOut, eff_act, batch_size,
                        has_dense, m.bufX, m.bufNorm, m.bufMoeH1, has_la) != 0) {
                    return -1;
                }
                enc = *io_enc;
            } else if (can_grouped) {
                C_MoeRouterGemmP rgp = { c.moe_num_experts, h, batch_size, 0u };
                [enc setComputePipelineState:g_p_moe_router_gemm_f16];
                [enc setBuffer:m.bufX offset:0 atIndex:0];
                [enc setBuffer:lb.moeRouterProjF16 offset:0 atIndex:1];
                [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:2];
                [enc setBytes:&rgp length:sizeof(rgp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((c.moe_num_experts + 7u) / 8u, (batch_size + 7u) / 8u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                encode_add_router_linear_bias(enc, lb, m.bufMoeRouterLogits, c.moe_num_experts, batch_size);
                uint32_t eff_mode = (c.moe_mode >= PRISM_METAL_MOE_SPARSE_SOFTMAX) ? c.moe_mode : PRISM_METAL_MOE_SPARSE_SOFTMAX;
                C_SparseRouterP rp = {
                    c.moe_num_experts, c.moe_top_k, eff_mode,
                    lb.moeRouterBias ? 1u : 0u, (c.attn_flags & 32u) ? 1u : 0u, lb.moePerExpertScale ? 1u : 0u
                };
                [enc setComputePipelineState:g_p_sparse_moe_router_batch];
                [enc setBuffer:m.bufMoeRouterLogits offset:0 atIndex:0];
                [enc setBuffer:(lb.moeRouterBias ?: m.dummyBias) offset:0 atIndex:1];
                [enc setBuffer:(lb.moePerExpertScale ?: m.dummyBias) offset:0 atIndex:2];
                [enc setBuffer:m.bufMoeTopIdx offset:0 atIndex:3];
                [enc setBuffer:m.bufMoeTopW offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                encode_moe_experts_batched(io_cmd, io_enc, m, lb, moe_in, m.bufMoeOut, eff_act, batch_size);
                enc = *io_enc;
            } else {
                for (uint32_t b = 0u; b < batch_size; ++b) {
                    size_t tok_off = (size_t)b * h_bytes;
                    encode_sparse_moe_router_dispatch(enc, m, lb, m.bufX, tok_off);
                    encode_moe_experts_token_at_off(enc, m, lb, moe_in, tok_off, m.bufMoeOut, tok_off);
                }
            }
            if (has_dense) {
                if (lb.q4SharedGateF16) {
                    if (!g_p_gated_shared_add_batch) {
                        return -1;
                    }
                    [enc setComputePipelineState:g_p_gated_shared_add_batch];
                    [enc setBuffer:m.bufX offset:0 atIndex:0];
                    [enc setBuffer:lb.q4SharedGateF16 offset:0 atIndex:1];
                    [enc setBuffer:m.bufMoeH1 offset:0 atIndex:2];
                    [enc setBuffer:m.bufMoeOut offset:0 atIndex:3];
                    [enc setBytes:&h length:sizeof(h) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    encode_vec_add_f32(enc, m.bufMoeOut, 0u, m.bufMoeH1, 0u, batch_size * h);
                }
            }
        } else if (!has_dense) {
            uint32_t z_n = batch_size * h;
            [enc setComputePipelineState:g_p_moe_zero_f32];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
            [enc setBytes:&z_n length:sizeof(z_n) atIndex:1];
            uint32_t ztg = (z_n < 256u) ? z_n : 256u;
            [enc dispatchThreads:MTLSizeMake(z_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(ztg ? ztg : 1u, 1, 1)];
        }

        id<MTLBuffer> next_norm = nil;
        if (l + 1u < c.num_layers) {
            if (!m.layers[l + 1u].hasQ4Ple) {
                next_norm = m.layers[l + 1u].q4AttnHcNorm;
            }
        } else if (compute_last_logits || compute_last_argmax) {
            next_norm = m.q4FinalHcNorm;
        }
        if (next_norm) {
            C_Q4HcP inj_mlp_p = { hc, h, c.qwen4_hc_lowrank, c.rms_norm_eps, 0u, 1u, 0u };
            [enc setComputePipelineState:g_p_q4_hc_inj_norm_batch];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
            [enc setBuffer:m.dummyBias offset:0 atIndex:1];
            [enc setBuffer:m.dummyBias offset:0 atIndex:2];
            [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
            [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
            [enc setBuffer:next_norm offset:0 atIndex:5];
            [enc setBuffer:m.bufHcNormed offset:0 atIndex:6];
            [enc setBytes:&inj_mlp_p length:sizeof(inj_mlp_p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(hc, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            hc_pre_normed = 1;
        } else {
            uint32_t with_shared = 0u;
            [enc setComputePipelineState:g_p_q4_hc_inj_batch];
            [enc setBuffer:m.bufMoeOut offset:0 atIndex:0];
            [enc setBuffer:m.dummyBias offset:0 atIndex:1];
            [enc setBuffer:m.dummyBias offset:0 atIndex:2];
            [enc setBuffer:m.bufHcInject offset:0 atIndex:3];
            [enc setBuffer:m.bufHcStreams offset:0 atIndex:4];
            [enc setBytes:&h length:sizeof(h) atIndex:5];
            [enc setBytes:&hc length:sizeof(hc) atIndex:6];
            [enc setBytes:&with_shared length:sizeof(with_shared) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(h, batch_size, 1)
                threadsPerThreadgroup:MTLSizeMake(h < 64u ? h : 64u, batch_size < 4u ? batch_size : 4u, 1)];
            hc_pre_normed = 0;
        }
    }

    if (compute_last_logits || compute_last_argmax) {
        uint32_t lm_wht = (m.lmHeadW && !m.lmHeadNoWht && prism_quant_spec_uses_wht(m.lmHeadQuant)) ? adaptive_wht_block(h, wht) : 1u;
        encode_q4_hc_read_batch(
            enc, m, m.q4FinalHcNorm, m.q4FinalHcDownF16, m.q4FinalHcUpF16, nil,
            nil, m.bufNorm, lm_wht, 0u, hc_pre_normed, batch_size);
        encode_lm_head_projection_off(enc, m, m.bufNorm, (NSUInteger)(batch_size - 1u) * (NSUInteger)h_bytes);
        if (c.final_logit_softcap > 0.0f) {
            uint32_t vs = c.vocab_size;
            float cap = c.final_logit_softcap;
            [enc setComputePipelineState:g_p_softcap];
            [enc setBuffer:m.bufLogits offset:0 atIndex:0];
            [enc setBytes:&vs length:sizeof(vs) atIndex:1];
            [enc setBytes:&cap length:sizeof(cap) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(vs, 1, 1) threadsPerThreadgroup:MTLSizeMake(vs < 256u ? vs : 256u, 1, 1)];
        }
        if (compute_last_argmax) {
            encode_argmax_f32_off(enc, m, m.bufLogits, 0u, 0u, c.vocab_size);
        }
    }
    return 0;
}

static int encode_prefill_chunk_ex_buf(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    const uint32_t* token_ids,
    uint32_t batch_size,
    uint32_t start_pos,
    int compute_last_logits,
    int compute_last_argmax,
    int compute_last_hidden,
    const uint32_t* rerank_rope_pos,
    const uint32_t* rerank_doc_starts,
    uint32_t rerank_prefix_len,
    const float* ple_tok_batch,
    const uint64_t* tree_masks,
    id<MTLBuffer> ple_tok_buf_opt
) {
    id<MTLComputeCommandEncoder> enc = *io_enc;
    [m recordKvHighWater:(start_pos + batch_size) forSlot:m.activeKvSlot];
    int is_tree = (tree_masks != NULL && rerank_rope_pos != NULL);
    int is_rerank = (!is_tree && rerank_rope_pos != NULL && rerank_doc_starts != NULL);
    int use_q4_ple = (ple_tok_batch != NULL && m.cfg.ple_dim == 0u && m.cfg.qwen4_hc_count > 0u && m.q4FinalHcNorm && prism_model_has_q4_ple(m));
    if (batch_size == 1u && !compute_last_hidden && !is_rerank && !is_tree && ple_tok_batch == NULL && !use_q4_ple) {
        return encode_single_token(
            io_cmd, io_enc, m, token_ids[0], start_pos,
            compute_last_logits, compute_last_argmax, NULL, 0u);
    }
    int use_gpu_ple_tbl = (ple_tok_batch == NULL && m.cfg.ple_dim > 0u && m.pleModelProjW != nil && m.pleTableBuf != nil);
    if (use_gpu_ple_tbl && !ensure_ple_batch_buffers_locked(m, batch_size)) {
        return -1;
    }
    id<MTLBuffer> ple_tok_dst = ple_tok_buf_opt ? ple_tok_buf_opt : m.bufPleTokBatch;
    int use_ple = ((ple_tok_batch != NULL || use_gpu_ple_tbl)
        && m.cfg.ple_dim > 0u && m.pleModelProjW && ple_tok_dst && m.bufPleCtxBatch);
    if (m.cfg.qwen4_hc_count > 0u && m.q4FinalHcNorm) {
        if (compute_last_hidden || is_rerank || is_tree || use_ple) {
            return -1;
        }
        return encode_qwen4_prefill_chunk(
            io_cmd, io_enc, m, token_ids, batch_size, start_pos,
            compute_last_logits, compute_last_argmax,
            use_q4_ple ? ple_tok_batch : NULL);
    }
    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t wht = c.wht_block_size;
    size_t h_bytes = (size_t)h * sizeof(float);

    float emb_scale = (c.embed_scale > 0.0f) ? c.embed_scale : 1.0f;
    encode_embed_lookup_batch(enc, m, m.bufX, token_ids, batch_size, 1u, emb_scale);

    if (use_ple) {
        PrismMetalQuantSpec pm_q = prism_decode_ple_quant_spec(m.pleModelProjW4);
        uint32_t total_ple = c.num_layers * c.ple_dim;
        size_t ple_row_bytes = (size_t)total_ple * sizeof(float);
        if (ple_tok_batch != NULL) {
            memcpy([ple_tok_dst contents], ple_tok_batch, (size_t)batch_size * ple_row_bytes);
        } else {
            encode_ple_table_lookup(enc, m, token_ids, batch_size, ple_tok_dst);
        }
        id<MTLBuffer> pm_in = m.bufX;
        if (prism_quant_spec_uses_wht(pm_q)) {
            encode_copy_wht_batch(enc, m.bufX, m.bufNorm, h, batch_size, wht);
            pm_in = m.bufNorm;
        }
        encode_gemm_quant_batch_spec_off(enc, m, pm_in, 0u, m.pleModelProjW, m.pleModelProjS, nil, m.bufPleCtxBatch, 0u, total_ple, h, c.group_size, pm_q, 0u, batch_size);
        C_PleCombP pcp = { c.ple_dim, 1.0f / sqrtf((float)h), c.rms_norm_eps, c.num_layers };
        [enc setComputePipelineState:g_p_ple_combine];
        [enc setBuffer:m.bufPleCtxBatch offset:0 atIndex:0];
        [enc setBuffer:ple_tok_dst offset:0 atIndex:1];
        [enc setBuffer:m.pleProjNorm offset:0 atIndex:2];
        [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(c.num_layers, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        PrismMetalLayerBuffers* lb = m.layers[l];
        int need_raw = 0, need_wht = 0;
        layer_in_norm_flags(lb, &need_raw, &need_wht);
        prism_qsa_adjust_in_norm_flags(lb, &need_raw, &need_wht);
        id<MTLBuffer> in_raw = m.bufNorm;
        id<MTLBuffer> in_wht = m.bufNorm;
        prepare_norm_dual(enc, m, m.bufX, lb.inputNorm, h, c.rms_norm_eps, wht, batch_size, need_raw, need_wht, &in_raw, &in_wht);

        if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
            uint32_t l_kv_heads = lb.numKvHeads;
            uint32_t l_head_dim = lb.headDim;
            uint32_t q_dim = c.num_q_heads * l_head_dim;
            uint32_t kv_dim = l_kv_heads * l_head_dim;
            uint32_t q_out_dim = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            id<MTLBuffer> q_dst = c.attn_output_gate ? m.bufQRaw : m.bufQ;
            id<MTLBuffer> q_buf_used = m.bufQ;
            id<MTLBuffer> k_buf_used = m.bufK;
            id<MTLBuffer> v_buf_used = m.bufV;
            size_t k_off_used = 0u, v_off_used = 0u;
            uint32_t q_stride = 0u, kv_stride = 0u;
            int is_kv_shared = (lb.kvSourceLayer >= 0);

            if (!is_kv_shared && lb.qkvFused && m.bufQkvAll) {
                uint32_t total_qkv = q_out_dim + 2u * kv_dim;
                id<MTLBuffer> qkv_in = prism_quant_spec_uses_wht(lb.qkvFusedQuant) ? in_wht : in_raw;
                encode_gemm_quant_batch_spec_off(enc, m, qkv_in, 0u, lb.qkvW, lb.qkvS, lb.qkvB, m.bufQkvAll, 0u, total_qkv, h, c.group_size, lb.qkvFusedQuant, 0u, batch_size);
                if (c.attn_output_gate) {
                    C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, total_qkv };
                    [enc setComputePipelineState:g_p_split_q_gate];
                    [enc setBuffer:m.bufQkvAll offset:0 atIndex:0];
                    [enc setBuffer:m.bufQ offset:0 atIndex:1];
                    [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(q_dim, batch_size, 1)
                        threadsPerThreadgroup:MTLSizeMake(q_dim < 64u ? q_dim : 64u, batch_size < 4u ? batch_size : 4u, 1)];
                } else {
                    q_buf_used = m.bufQkvAll;
                    q_stride = total_qkv;
                }
                k_buf_used = m.bufQkvAll;
                k_off_used = (size_t)q_out_dim * sizeof(float);
                v_buf_used = m.bufQkvAll;
                v_off_used = (size_t)(q_out_dim + kv_dim) * sizeof(float);
                kv_stride = total_qkv;
            } else {
                PrismMetalQuantSpec sq = lb.slotQuants.slots[SLOT_Q];
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sq) ? in_wht : in_raw, 0u, lb.qW, lb.qS, lb.qB, q_dst, 0u, q_out_dim, h, c.group_size, sq, 0u, batch_size);
                if (c.attn_output_gate) {
                    C_SplitQGateParams sp = { c.num_q_heads, l_head_dim, 0u };
                    [enc setComputePipelineState:g_p_split_q_gate];
                    [enc setBuffer:m.bufQRaw offset:0 atIndex:0];
                    [enc setBuffer:m.bufQ offset:0 atIndex:1];
                    [enc setBuffer:m.bufAttnGate offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(q_dim, batch_size, 1)
                        threadsPerThreadgroup:MTLSizeMake(q_dim < 64u ? q_dim : 64u, batch_size < 4u ? batch_size : 4u, 1)];
                }
                if (!is_kv_shared) {
                    PrismMetalQuantSpec sk = lb.slotQuants.slots[SLOT_K];
                    PrismMetalQuantSpec sv = lb.slotQuants.slots[SLOT_V];
                    encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sk) ? in_wht : in_raw, 0u, lb.kW, lb.kS, lb.kB, m.bufK, 0u, kv_dim, h, c.group_size, sk, 0u, batch_size);
                    encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sv) ? in_wht : in_raw, 0u, lb.vW, lb.vS, lb.vB, m.bufV, 0u, kv_dim, h, c.group_size, sv, 0u, batch_size);
                }
            }

            PrismMetalLayerBuffers* kv_lb = is_kv_shared ? m.layers[(uint32_t)lb.kvSourceLayer] : lb;
            encode_rope_kv_with_inv_freq(
                enc, m, lb, kv_lb, q_buf_used, k_buf_used, k_off_used, v_buf_used, v_off_used,
                start_pos, q_stride, kv_stride, (is_rerank || is_tree) ? rerank_rope_pos : NULL, batch_size,
                0u, 0u, 0u, 0u, 0u);

            float attn_scale = (c.attn_flags & 2u) ? 1.0f : (1.0f / sqrtf((float)l_head_dim));
            uint32_t has_sinks = (lb.attnSinks != nil) ? 1u : 0u;
            int can_flash = !is_tree && !lb.hasQsa && (l_head_dim == 64u || l_head_dim == 128u || l_head_dim == 256u || l_head_dim == 512u) && (is_rerank || batch_size >= 16u);
            if (lb.hasQsa && !is_tree && !is_rerank) {
                if (prism_qsa_encode_attention(enc, m, lb, kv_lb, in_raw, in_wht, q_buf_used, q_stride, start_pos, batch_size) != 0) {
                    return -1;
                }
            } else if (can_flash) {
                C_FlashAttnParams fap = {
                    c.num_q_heads, l_kv_heads, l_head_dim, start_pos, batch_size,
                    rerank_prefix_len, lb.slidingWindow, q_stride, is_rerank ? 1u : 0u,
                    attn_scale, c.attn_logit_softcap, kv_lb.kvCap,
                    m.kvDtype, m.activeKvSlot * kv_lb.kvCap, has_sinks
                };
                [enc setComputePipelineState:g_p_flash_attn];
                [enc setBuffer:q_buf_used offset:0 atIndex:0];
                [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
                [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
                [enc setBuffer:m.bufAttn offset:0 atIndex:3];
                if (is_rerank) {
                    [enc setBytes:rerank_doc_starts length:(size_t)batch_size * sizeof(uint32_t) atIndex:4];
                } else {
                    [enc setBuffer:m.dummyBias offset:0 atIndex:4];
                }
                [enc setBytes:&fap length:sizeof(fap) atIndex:5];
                [enc setBuffer:kv_lb.kScale offset:0 atIndex:6];
                [enc setBuffer:kv_lb.vScale offset:0 atIndex:7];
                [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:8];
                uint32_t d_tiles = (l_head_dim + 127u) / 128u;
                [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, (batch_size + 31u) / 32u, d_tiles)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                C_AttnParams ap = {
                    c.num_q_heads, l_kv_heads, l_head_dim, start_pos + 1u, c.max_seq_len,
                    lb.slidingWindow, attn_scale, c.attn_logit_softcap, q_stride, kv_lb.kvCap, 1u,
                    m.kvDtype, m.activeKvSlot * kv_lb.kvCap,
                    is_tree ? start_pos : 0u,
                    is_tree ? batch_size : 0u,
                    has_sinks
                };
                [enc setComputePipelineState:g_p_attn];
                [enc setBuffer:q_buf_used offset:0 atIndex:0];
                [enc setBuffer:kv_lb.kCache offset:0 atIndex:1];
                [enc setBuffer:kv_lb.vCache offset:0 atIndex:2];
                [enc setBuffer:m.bufAttn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc setBuffer:kv_lb.kScale offset:0 atIndex:5];
                [enc setBuffer:kv_lb.vScale offset:0 atIndex:6];
                if (is_tree) {
                    [enc setBytes:tree_masks length:(size_t)batch_size * sizeof(uint64_t) atIndex:7];
                    [enc setBytes:rerank_rope_pos length:(size_t)batch_size * sizeof(uint32_t) atIndex:8];
                } else {
                    [enc setBuffer:m.dummyBias offset:0 atIndex:7];
                    [enc setBuffer:m.dummyBias offset:0 atIndex:8];
                }
                [enc setBuffer:(lb.attnSinks ?: m.dummyBias) offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(c.num_q_heads, batch_size, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            PrismMetalQuantSpec so = lb.slotQuants.slots[SLOT_O];
            int o_wht_on = prism_quant_spec_uses_wht(so);
            uint32_t o_blk = o_wht_on ? adaptive_wht_block(q_dim, wht) : 1u;
            if (c.attn_output_gate) {
                uint32_t total_q = batch_size * q_dim;
                uint32_t fused_wht = (o_blk == 128u && (total_q & 127u) == 0u) ? 128u : 1u;
                [enc setComputePipelineState:g_p_mul_sigmoid];
                [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                [enc setBuffer:m.bufAttnGate offset:0 atIndex:1];
                [enc setBytes:&total_q length:sizeof(total_q) atIndex:2];
                [enc setBytes:&fused_wht length:sizeof(fused_wht) atIndex:3];
                if (fused_wht == 128u) {
                    [enc dispatchThreadgroups:MTLSizeMake(total_q / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    uint32_t tg = 128u;
                    [enc dispatchThreadgroups:MTLSizeMake((total_q + tg - 1u) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
                if (o_wht_on && fused_wht != 128u && o_blk > 1u) {
                    uint32_t n_blks = total_q / o_blk;
                    uint32_t tg = o_blk >= 64u ? 64u : 32u;
                    [enc setComputePipelineState:g_p_wht];
                    [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                    [enc setBytes:&total_q length:sizeof(total_q) atIndex:1];
                    [enc setBytes:&o_blk length:sizeof(o_blk) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
            } else if (o_wht_on && o_blk > 1u) {
                uint32_t total_n = batch_size * q_dim;
                uint32_t n_blks = total_n / o_blk;
                uint32_t tg = o_blk >= 64u ? 64u : 32u;
                [enc setComputePipelineState:g_p_wht];
                [enc setBuffer:m.bufAttn offset:0 atIndex:0];
                [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
                [enc setBytes:&o_blk length:sizeof(o_blk) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
            if (lb.attnPostNorm) {
                encode_gemm_quant_batch_spec_off(enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufNorm, 0u, h, q_dim, c.group_size, so, 0u, batch_size);
                C_NormAddParams nap = { h, c.rms_norm_eps, 1.0f, 1u };
                [enc setComputePipelineState:g_p_rmsnorm_add];
                [enc setBuffer:m.bufNorm offset:0 atIndex:0];
                [enc setBuffer:lb.attnPostNorm offset:0 atIndex:1];
                [enc setBuffer:m.bufX offset:0 atIndex:2];
                [enc setBytes:&nap length:sizeof(nap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_gemm_quant_batch_spec_off(enc, m, m.bufAttn, 0u, lb.oW, lb.oS, lb.oB, m.bufX, 0u, h, q_dim, c.group_size, so, 1u, batch_size);
            }
        } else {
            uint32_t key_dim = c.gdn_num_k_heads * c.gdn_k_head_dim;
            uint32_t value_dim = c.gdn_num_v_heads * c.gdn_v_head_dim;
            uint32_t conv_dim = 2u * key_dim + value_dim;
            id<MTLBuffer> qkv_buf = m.bufGdnQkv;
            id<MTLBuffer> z_buf = m.bufGdnZ;
            id<MTLBuffer> a_buf = m.bufGdnA;
            id<MTLBuffer> b_buf = m.bufGdnB;
            size_t z_off = 0u, a_off = 0u, b_off = 0u;
            uint32_t row_stride = 0u;

            if (lb.gdnFused && m.bufGdnAll) {
                uint32_t all_dim = conv_dim + value_dim + 2u * c.gdn_num_v_heads;
                id<MTLBuffer> gin = prism_quant_spec_uses_wht(lb.gdnFusedQuant) ? in_wht : in_raw;
                encode_gemm_quant_batch_spec_off(enc, m, gin, 0u, lb.gdnInAllW, lb.gdnInAllS, nil, m.bufGdnAll, 0u, all_dim, h, c.group_size, lb.gdnFusedQuant, 0u, batch_size);
                qkv_buf = m.bufGdnAll;
                z_buf = m.bufGdnAll;
                z_off = (size_t)conv_dim * sizeof(float);
                a_buf = m.bufGdnAll;
                a_off = (size_t)(conv_dim + value_dim) * sizeof(float);
                b_buf = m.bufGdnAll;
                b_off = (size_t)(conv_dim + value_dim + c.gdn_num_v_heads) * sizeof(float);
                row_stride = all_dim;
            } else {
                PrismMetalQuantSpec sqkv = lb.slotQuants.slots[SLOT_GDN_QKV];
                PrismMetalQuantSpec sz = lb.slotQuants.slots[SLOT_GDN_Z];
                PrismMetalQuantSpec sa = lb.slotQuants.slots[SLOT_GDN_A];
                PrismMetalQuantSpec sb = lb.slotQuants.slots[SLOT_GDN_B];
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sqkv) ? in_wht : in_raw, 0u, lb.gdnInQkvW, lb.gdnInQkvS, nil, m.bufGdnQkv, 0u, conv_dim, h, c.group_size, sqkv, 0u, batch_size);
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sz) ? in_wht : in_raw, 0u, lb.gdnInZW, lb.gdnInZS, nil, m.bufGdnZ, 0u, value_dim, h, c.group_size, sz, 0u, batch_size);
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sa) ? in_wht : in_raw, 0u, lb.gdnInAW, lb.gdnInAS, nil, m.bufGdnA, 0u, c.gdn_num_v_heads, h, c.group_size, sa, 0u, batch_size);
                encode_gemm_quant_batch_spec_off(enc, m, prism_quant_spec_uses_wht(sb) ? in_wht : in_raw, 0u, lb.gdnInBW, lb.gdnInBS, nil, m.bufGdnB, 0u, c.gdn_num_v_heads, h, c.group_size, sb, 0u, batch_size);
            }

            NSUInteger conv_slot_off = (NSUInteger)((size_t)m.activeKvSlot * lb.convSlotBytes);
            NSUInteger ssm_slot_off = (NSUInteger)((size_t)m.activeKvSlot * lb.ssmSlotBytes);
            uint32_t reset_state = (start_pos == 0u) ? 1u : 0u;
            C_GdnConvParams cp = { conv_dim, c.gdn_conv_kernel, reset_state, batch_size, row_stride };
            [enc setComputePipelineState:g_p_gdn_conv];
            [enc setBuffer:qkv_buf offset:0 atIndex:0];
            [enc setBuffer:lb.gdnConv1dW offset:0 atIndex:1];
            [enc setBuffer:lb.convState offset:conv_slot_off atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(conv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(conv_dim < 256u ? conv_dim : 256u, 1, 1)];

            uint32_t gdn_flags = reset_state | ((c.attn_flags & 64u) ? 2u : 0u);
            C_GdnRecurParams rp = {
                c.gdn_num_k_heads, c.gdn_k_head_dim, c.gdn_num_v_heads, c.gdn_v_head_dim,
                key_dim, gdn_flags, batch_size, row_stride, row_stride
            };
            if (batch_size >= 8u && c.gdn_k_head_dim == 128u && c.gdn_v_head_dim == 128u) {
                [enc setComputePipelineState:g_p_gdn_chunk];
                [enc setBuffer:qkv_buf offset:0 atIndex:0];
                [enc setBuffer:a_buf offset:a_off atIndex:1];
                [enc setBuffer:b_buf offset:b_off atIndex:2];
                [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
                [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
                [enc setBuffer:lb.ssmState offset:ssm_slot_off atIndex:5];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (batch_size == 1u && c.gdn_k_head_dim <= 128u && g_p_gdn_recur_decode != nil) {
                uint32_t v_tiles = (c.gdn_v_head_dim + 31u) / 32u;
                [enc setComputePipelineState:g_p_gdn_recur_decode];
                [enc setBuffer:qkv_buf offset:0 atIndex:0];
                [enc setBuffer:a_buf offset:a_off atIndex:1];
                [enc setBuffer:b_buf offset:b_off atIndex:2];
                [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
                [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
                [enc setBuffer:lb.ssmState offset:ssm_slot_off atIndex:5];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                uint32_t v_tiles = (c.gdn_v_head_dim + 31u) / 32u;
                [enc setComputePipelineState:g_p_gdn_recur];
                [enc setBuffer:qkv_buf offset:0 atIndex:0];
                [enc setBuffer:a_buf offset:a_off atIndex:1];
                [enc setBuffer:b_buf offset:b_off atIndex:2];
                [enc setBuffer:lb.gdnALog offset:0 atIndex:3];
                [enc setBuffer:lb.gdnDtBias offset:0 atIndex:4];
                [enc setBuffer:lb.ssmState offset:ssm_slot_off atIndex:5];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads * v_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            PrismMetalQuantSpec sout = lb.slotQuants.slots[SLOT_GDN_OUT];
            int out_wht_on = prism_quant_spec_uses_wht(sout);
            uint32_t out_blk = out_wht_on ? adaptive_wht_block(value_dim, wht) : 1u;
            uint32_t fused_wht = (c.gdn_v_head_dim == 128u && out_blk == 128u) ? 128u : 1u;
            uint32_t gate_sig = (c.attn_flags & 8u) ? 1u : 0u;
            C_GdnNormParams gnp = { c.gdn_num_v_heads, c.gdn_v_head_dim, c.rms_norm_eps, fused_wht, row_stride, gate_sig };
            [enc setComputePipelineState:g_p_gdn_norm];
            [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
            [enc setBuffer:z_buf offset:z_off atIndex:1];
            [enc setBuffer:lb.gdnNormW offset:0 atIndex:2];
            [enc setBytes:&gnp length:sizeof(gnp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(c.gdn_num_v_heads, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (out_wht_on && fused_wht != 128u && out_blk > 1u) {
                uint32_t total_n = batch_size * value_dim;
                uint32_t n_blks = total_n / out_blk;
                uint32_t tg = out_blk >= 64u ? 64u : 32u;
                [enc setComputePipelineState:g_p_wht];
                [enc setBuffer:m.bufGdnOut offset:0 atIndex:0];
                [enc setBytes:&total_n length:sizeof(total_n) atIndex:1];
                [enc setBytes:&out_blk length:sizeof(out_blk) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
            encode_gemm_quant_batch_spec_off(enc, m, m.bufGdnOut, 0u, lb.gdnOutW, lb.gdnOutS, nil, m.bufX, 0u, h, value_dim, c.group_size, sout, 1u, batch_size);
        }

        if (encode_layer_mlp_and_moe(io_cmd, io_enc, m, lb, l, batch_size, use_ple, m.bufPleCtxBatch, m.bufPleGateBatch, m.bufPleActBatch) != 0) {
            return -1;
        }
        enc = *io_enc;
    }

    size_t last_off = (size_t)(batch_size - 1u) * h_bytes;
    if (compute_last_hidden) {
        C_NormParams np_f = { h, c.rms_norm_eps, 1u, 0u };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:m.bufX offset:last_off atIndex:0];
        [enc setBuffer:m.finalNorm offset:0 atIndex:1];
        [enc setBuffer:m.bufNorm offset:0 atIndex:2];
        [enc setBytes:&np_f length:sizeof(np_f) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (compute_last_logits || compute_last_argmax) {
        uint32_t lm_wht = (m.lmHeadW && !m.lmHeadNoWht && prism_quant_spec_uses_wht(m.lmHeadQuant)) ? adaptive_wht_block(h, wht) : 1u;
        C_NormParams np_f = { h, c.rms_norm_eps, lm_wht, 0u };
        [enc setComputePipelineState:g_p_rmsnorm];
        [enc setBuffer:m.bufX offset:last_off atIndex:0];
        [enc setBuffer:m.finalNorm offset:0 atIndex:1];
        [enc setBuffer:m.bufNorm offset:0 atIndex:2];
        [enc setBytes:&np_f length:sizeof(np_f) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_lm_head_projection(enc, m, m.bufNorm);
        if (c.final_logit_softcap > 0.0f) {
            uint32_t vs = c.vocab_size;
            float cap = c.final_logit_softcap;
            [enc setComputePipelineState:g_p_softcap];
            [enc setBuffer:m.bufLogits offset:0 atIndex:0];
            [enc setBytes:&vs length:sizeof(vs) atIndex:1];
            [enc setBytes:&cap length:sizeof(cap) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(vs, 1, 1) threadsPerThreadgroup:MTLSizeMake(vs < 256u ? vs : 256u, 1, 1)];
        }
        if (compute_last_argmax) {
            encode_argmax_f32_off(enc, m, m.bufLogits, 0u, 0u, c.vocab_size);
        }
    }
    return 0;
}

static int encode_prefill_chunk_ex(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    const uint32_t* token_ids,
    uint32_t batch_size,
    uint32_t start_pos,
    int compute_last_logits,
    int compute_last_argmax,
    int compute_last_hidden,
    const uint32_t* rerank_rope_pos,
    const uint32_t* rerank_doc_starts,
    uint32_t rerank_prefix_len,
    const float* ple_tok_batch,
    const uint64_t* tree_masks
) {
    return encode_prefill_chunk_ex_buf(
        io_cmd, io_enc, m, token_ids, batch_size, start_pos,
        compute_last_logits, compute_last_argmax, compute_last_hidden,
        rerank_rope_pos, rerank_doc_starts, rerank_prefix_len,
        ple_tok_batch, tree_masks, nil);
}

static int prism_wait_prefill_cb(id<MTLCommandBuffer> cb, const char* tag) {
    if (!cb) return 0;
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError* cerr = [cb error];
        fprintf(stderr, "[prism_hal_metal] %s: cmd status=%ld err=%s\n",
                tag, (long)[cb status],
                cerr ? [[cerr localizedDescription] UTF8String] : "none");
        NSArray<id<MTLCommandBufferEncoderInfo>>* infos = cerr.userInfo[MTLCommandBufferEncoderInfoErrorKey];
        for (id<MTLCommandBufferEncoderInfo> info in infos) {
            if (info.errorState != MTLCommandEncoderErrorStateCompleted) {
                fprintf(stderr, "[prism_hal_metal]   fault encoder='%s' state=%ld signposts=%s\n",
                        info.label ? [info.label UTF8String] : "(none)",
                        (long)info.errorState,
                        info.debugSignposts ? [[info.debugSignposts componentsJoinedByString:@","] UTF8String] : "");
            }
        }
        return -1;
    }
    return 0;
}

int prism_metal_graph_prefill_tokens(
    uint64_t model_handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_logits,
    uint32_t* out_last_argmax
) {
    if (model_handle == 0 || !g_models || !token_ids || num_tokens == 0) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        if ((num_tokens > 1u && prism_model_has_q4_ple(m)) ||
            start_pos > m.cfg.max_seq_len || num_tokens > m.cfg.max_seq_len - start_pos ||
            !prism_metal_ensure_kv_capacity(m, start_pos + num_tokens)) {
            [m unlockModel];
            return -1;
        }
        for (uint32_t i = 0; i < num_tokens; ++i) {
            if (token_ids[i] >= m.cfg.vocab_size) {
                [m unlockModel];
                return -1;
            }
        }
        if (m.cfg.ple_dim > 0u && m.pleModelProjW != nil && m.pleTableBuf != nil && num_tokens > 1u) {
            uint32_t req_cap = (num_tokens < 512u) ? num_tokens : 512u;
            if (!ensure_ple_batch_buffers_locked(m, req_cap)) {
                [m unlockModel];
                return -1;
            }
        }
        /* 2-in-flight command buffers (4 chunks = 2048 tokens each) overlap CPU encoding with GPU
         * execution while preventing macOS GPU watchdog timeouts on 64K-256K prefills. */
        uint32_t idx = 0;
        id<MTLCommandBuffer> inflight[2] = { nil, nil };
        uint32_t slot = 0u;
        while (idx < num_tokens) {
            if (inflight[slot] != nil) {
                if (prism_wait_prefill_cb(inflight[slot], "prefill_tokens") != 0) {
                    inflight[slot] = nil;
                    if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                    [m unlockModel];
                    return -1;
                }
                inflight[slot] = nil;
            }
            id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            uint32_t chunks_in_cb = 0;
            while (idx < num_tokens && chunks_in_cb < 4u) {
                uint32_t chunk = num_tokens - idx;
                if (chunk > 512u) chunk = 512u;
                int is_last_chunk = (idx + chunk == num_tokens);
                if (encode_prefill_chunk_ex(
                        &cmd, &enc, m, token_ids + idx, chunk, start_pos + idx,
                        is_last_chunk && (out_last_logits != NULL),
                        is_last_chunk && (out_last_argmax != NULL),
                        0, NULL, NULL, 0u, NULL, NULL
                    ) != 0) {
                    if (enc) [enc endEncoding];
                    if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                    [m unlockModel];
                    return -1;
                }
                idx += chunk;
                chunks_in_cb++;
            }
            if (m.encodeError) {
                if (enc) [enc endEncoding];
                if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                fprintf(stderr, "[prism_hal_metal] prefill: encodeError set during chunk (num_tokens=%u)\n", num_tokens);
                [m unlockModel];
                return -1;
            }
            [enc endEncoding];
            [cmd commit];
            inflight[slot] = cmd;
            slot ^= 1u;
        }
        for (uint32_t s = 0u; s < 2u; ++s) {
            id<MTLCommandBuffer> cb = inflight[slot];
            inflight[slot] = nil;
            slot ^= 1u;
            if (prism_wait_prefill_cb(cb, "prefill_tokens") != 0) {
                id<MTLCommandBuffer> rem_cb = inflight[slot];
                if (rem_cb != nil) [rem_cb waitUntilCompleted];
                [m unlockModel];
                return -1;
            }
        }
        if (out_last_logits) {
            memcpy(out_last_logits, [m.bufLogits contents], (size_t)m.cfg.vocab_size * sizeof(float));
        }
        if (out_last_argmax) {
            *out_last_argmax = *(const uint32_t*)[m.bufArgmax contents];
        }
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_prefill_last_hidden(
    uint64_t model_handle,
    const uint32_t* token_ids,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_hidden
) {
    if (model_handle == 0 || !g_models || !token_ids || num_tokens == 0 || !out_last_hidden) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        if (m.cfg.qwen4_hc_count > 0u || m.cfg.ple_dim > 0u ||
            (num_tokens > 1u && prism_model_has_q4_ple(m)) ||
            start_pos > m.cfg.max_seq_len || num_tokens > m.cfg.max_seq_len - start_pos ||
            !prism_metal_ensure_kv_capacity(m, start_pos + num_tokens)) {
            [m unlockModel];
            return -1;
        }
        for (uint32_t i = 0; i < num_tokens; ++i) {
            if (token_ids[i] >= m.cfg.vocab_size) {
                [m unlockModel];
                return -1;
            }
        }
        /* 2-in-flight command buffers (4 chunks = 2048 tokens each) overlap CPU encoding with GPU execution. */
        uint32_t idx = 0;
        id<MTLCommandBuffer> inflight[2] = { nil, nil };
        uint32_t slot = 0u;
        while (idx < num_tokens) {
            if (inflight[slot] != nil) {
                if (prism_wait_prefill_cb(inflight[slot], "prefill_last_hidden") != 0) {
                    inflight[slot] = nil;
                    if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                    [m unlockModel];
                    return -1;
                }
                inflight[slot] = nil;
            }
            id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            uint32_t chunks_in_cb = 0;
            while (idx < num_tokens && chunks_in_cb < 4u) {
                uint32_t chunk = num_tokens - idx;
                if (chunk > 512u) chunk = 512u;
                int is_last_chunk = (idx + chunk == num_tokens);
                if (encode_prefill_chunk_ex(&cmd, &enc, m, token_ids + idx, chunk, start_pos + idx, 0, 0, is_last_chunk, NULL, NULL, 0u, NULL, NULL) != 0) {
                    if (enc) [enc endEncoding];
                    if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                    [m unlockModel];
                    return -1;
                }
                idx += chunk;
                chunks_in_cb++;
            }
            if (m.encodeError) {
                if (enc) [enc endEncoding];
                if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                fprintf(stderr, "[prism_hal_metal] prefill: encodeError set during chunk (num_tokens=%u)\n", num_tokens);
                [m unlockModel];
                return -1;
            }
            [enc endEncoding];
            [cmd commit];
            inflight[slot] = cmd;
            slot ^= 1u;
        }
        for (uint32_t s = 0u; s < 2u; ++s) {
            id<MTLCommandBuffer> cb = inflight[slot];
            inflight[slot] = nil;
            slot ^= 1u;
            if (prism_wait_prefill_cb(cb, "prefill_last_hidden") != 0) {
                id<MTLCommandBuffer> rem_cb = inflight[slot];
                if (rem_cb != nil) [rem_cb waitUntilCompleted];
                [m unlockModel];
                return -1;
            }
        }
        memcpy(out_last_hidden, [m.bufNorm contents], (size_t)m.cfg.hidden_size * sizeof(float));
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_prefill_rerank_batch(
    uint64_t model_handle,
    const uint32_t* prefix_ids,
    uint32_t prefix_len,
    uint32_t prefix_cached_len,
    const uint32_t* doc_token_ids,
    const uint32_t* doc_offsets,
    uint32_t num_docs,
    float* out_last_hiddens
) {
    if (model_handle == 0 || !g_models || (prefix_len > 0u && !prefix_ids) || prefix_cached_len > prefix_len || !doc_token_ids || !doc_offsets || num_docs == 0 || !out_last_hiddens) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        uint32_t total_doc_tokens = doc_offsets[num_docs];
        if (m.cfg.qwen4_hc_count > 0u || m.cfg.ple_dim > 0u || total_doc_tokens == 0 ||
            prefix_len > m.cfg.max_seq_len || total_doc_tokens > m.cfg.max_seq_len - prefix_len ||
            !prism_metal_ensure_kv_capacity_ex(m, prefix_len + total_doc_tokens, 1)) {
            [m unlockModel];
            return -1;
        }
        for (PrismMetalLayerBuffers* lb in m.layers) {
            if (lb.layerKind == PRISM_METAL_LAYER_LINEAR_GDN) {
                [m unlockModel];
                return -1;
            }
            uint32_t lhd = lb.headDim > 0u ? lb.headDim : m.cfg.head_dim;
            if (lhd != 64u && lhd != 128u && lhd != 256u && lhd != 512u) {
                [m unlockModel];
                return -1;
            }
        }
        for (uint32_t i = 0; i < prefix_len; ++i) {
            if (prefix_ids[i] >= m.cfg.vocab_size) { [m unlockModel]; return -1; }
        }
        for (uint32_t i = 0; i < total_doc_tokens; ++i) {
            if (doc_token_ids[i] >= m.cfg.vocab_size) { [m unlockModel]; return -1; }
        }
        uint32_t* rope_pos = (uint32_t*)malloc((size_t)total_doc_tokens * sizeof(uint32_t));
        uint32_t* doc_starts = (uint32_t*)malloc((size_t)total_doc_tokens * sizeof(uint32_t));
        if (!rope_pos || !doc_starts) {
            free(rope_pos);
            free(doc_starts);
            [m unlockModel];
            return -1;
        }
        for (uint32_t d = 0; d < num_docs; ++d) {
            uint32_t s = doc_offsets[d];
            uint32_t e = doc_offsets[d + 1u];
            if (e <= s || e > total_doc_tokens) {
                free(rope_pos);
                free(doc_starts);
                [m unlockModel];
                return -1;
            }
            for (uint32_t k = s; k < e; ++k) {
                rope_pos[k] = prefix_len + (k - s);
                doc_starts[k] = prefix_len + s;
            }
        }
        size_t h = (size_t)m.cfg.hidden_size;
        if (!m.bufRerankOut || m.rerankOutCap < num_docs) {
            uint32_t new_cap = num_docs < 64u ? 64u : num_docs;
            m.bufRerankOut = [g_dev newBufferWithLength:(size_t)new_cap * h * sizeof(float) options:MTLResourceStorageModeShared];
            if (!m.bufRerankOut) {
                free(rope_pos);
                free(doc_starts);
                [m unlockModel];
                return -1;
            }
            m.rerankOutCap = new_cap;
        }
        id<MTLBuffer> out_buf = m.bufRerankOut;

        id<MTLCommandBuffer> cmd = [m.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        /* 1. Prefill uncached portion of shared Query prefix into KV cache [prefix_cached_len..prefix_len) */
        uint32_t p_idx = prefix_cached_len;
        while (p_idx < prefix_len) {
            uint32_t chunk = prefix_len - p_idx;
            if (chunk > 512u) chunk = 512u;
            if (encode_prefill_chunk_ex(&cmd, &enc, m, prefix_ids + p_idx, chunk, p_idx, 0, 0, 0, NULL, NULL, 0u, NULL, NULL) != 0) {
                free(rope_pos);
                free(doc_starts);
                if (enc) [enc endEncoding];
                [m unlockModel];
                return -1;
            }
            p_idx += chunk;
        }

        /* 2. Prefill all concatenated document suffixes in batched SGMM chunks with block-diagonal FlashAttn */
        uint32_t d_idx = 0;
        while (d_idx < total_doc_tokens) {
            uint32_t chunk = total_doc_tokens - d_idx;
            if (chunk > 512u) chunk = 512u;
            if (encode_prefill_chunk_ex(
                    &cmd, &enc, m, doc_token_ids + d_idx, chunk, prefix_len + d_idx,
                    0, 0, 0,
                    rope_pos + d_idx, doc_starts + d_idx, prefix_len, NULL, NULL
                ) != 0) {
                free(rope_pos);
                free(doc_starts);
                if (enc) [enc endEncoding];
                [m unlockModel];
                return -1;
            }
            /* Single batched rmsnorm_gather for all docs ending inside [d_idx, d_idx + chunk) */
            uint32_t g_src[256];
            uint32_t g_dst[256];
            uint32_t g_cnt = 0u;
            C_NormParams np_f = { m.cfg.hidden_size, m.cfg.rms_norm_eps, 1u, 0u };
            for (uint32_t d = 0; d < num_docs; ++d) {
                uint32_t last_tok = doc_offsets[d + 1u] - 1u;
                if (last_tok >= d_idx && last_tok < d_idx + chunk) {
                    if (g_cnt < 256u) {
                        g_src[g_cnt] = last_tok - d_idx;
                        g_dst[g_cnt] = d;
                        g_cnt++;
                    } else {
                        size_t src_off = (size_t)(last_tok - d_idx) * h * sizeof(float);
                        size_t dst_off = (size_t)d * h * sizeof(float);
                        [enc setComputePipelineState:g_p_rmsnorm];
                        [enc setBuffer:m.bufX offset:src_off atIndex:0];
                        [enc setBuffer:m.finalNorm offset:0 atIndex:1];
                        [enc setBuffer:out_buf offset:dst_off atIndex:2];
                        [enc setBytes:&np_f length:sizeof(np_f) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }
            if (g_cnt > 0u) {
                [enc setComputePipelineState:g_p_rmsnorm_gather];
                [enc setBuffer:m.bufX offset:0 atIndex:0];
                [enc setBuffer:m.finalNorm offset:0 atIndex:1];
                [enc setBytes:g_src length:(size_t)g_cnt * sizeof(uint32_t) atIndex:2];
                [enc setBytes:g_dst length:(size_t)g_cnt * sizeof(uint32_t) atIndex:3];
                [enc setBuffer:out_buf offset:0 atIndex:4];
                [enc setBytes:&np_f length:sizeof(np_f) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(g_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            d_idx += chunk;
        }

        if (m.encodeError) {
            free(rope_pos);
            free(doc_starts);
            if (enc) [enc endEncoding];
            [m unlockModel];
            return -1;
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        free(rope_pos);
        free(doc_starts);
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            [m unlockModel];
            return -1;
        }
        memcpy(out_last_hiddens, [out_buf contents], (size_t)num_docs * h * sizeof(float));
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_prefill_tokens_ple(
    uint64_t model_handle,
    const uint32_t* token_ids,
    const float* ple_tok_batch,
    uint32_t num_tokens,
    uint32_t start_pos,
    float* out_last_logits,
    uint32_t* out_last_argmax
) {
    if (model_handle == 0 || !g_models || !token_ids || !ple_tok_batch || num_tokens == 0u) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        m.encodeError = NO;
        int is_gemma4_ple = (m.cfg.ple_dim > 0u && m.pleModelProjW != nil);
        int is_q4_ple = (!is_gemma4_ple && m.cfg.qwen4_hc_count > 0u && m.q4FinalHcNorm != nil && prism_model_has_q4_ple(m));
        if ((!is_gemma4_ple && !is_q4_ple) ||
            start_pos > m.cfg.max_seq_len || num_tokens > m.cfg.max_seq_len - start_pos ||
            !prism_metal_ensure_kv_capacity(m, start_pos + num_tokens)) {
            [m unlockModel];
            return -1;
        }
        for (uint32_t i = 0u; i < num_tokens; ++i) {
            if (token_ids[i] >= m.cfg.vocab_size) {
                [m unlockModel];
                return -1;
            }
        }
        const uint32_t kPleChunkMax = 64u;
        uint32_t total_ple = is_gemma4_ple
            ? (m.cfg.num_layers * m.cfg.ple_dim)
            : prism_q4_ple_total_embed_dim(m);
        if (total_ple == 0u) {
            [m unlockModel];
            return -1;
        }
        if (is_gemma4_ple) {
            if (m.pleBatchCap < kPleChunkMax || !m.bufPleTokBatch || !m.bufPleCtxBatch || !m.bufPleGateBatch || !m.bufPleActBatch) {
                if (!ensure_ple_batch_buffers_locked(m, kPleChunkMax)) {
                    [m unlockModel];
                    return -1;
                }
            }
            size_t tok_b_bytes = (size_t)kPleChunkMax * total_ple * sizeof(float);
            if (!m.bufPleTokBatchB || [m.bufPleTokBatchB length] < tok_b_bytes) {
                m.bufPleTokBatchB = [g_dev newBufferWithLength:tok_b_bytes options:MTLResourceStorageModeShared];
                if (!m.bufPleTokBatchB) {
                    [m unlockModel];
                    return -1;
                }
            }
        }
        uint32_t idx = 0u;
        id<MTLCommandBuffer> inflight[2] = { nil, nil };
        uint32_t slot = 0u;
        while (idx < num_tokens) {
            if (inflight[slot] != nil) {
                if (prism_wait_prefill_cb(inflight[slot], "prefill_tokens_ple") != 0) {
                    inflight[slot] = nil;
                    if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                    [m unlockModel];
                    return -1;
                }
                inflight[slot] = nil;
            }
            if (is_q4_ple && inflight[slot ^ 1u] != nil) {
                if (prism_wait_prefill_cb(inflight[slot ^ 1u], "prefill_tokens_ple") != 0) {
                    inflight[slot ^ 1u] = nil;
                    [m unlockModel];
                    return -1;
                }
                inflight[slot ^ 1u] = nil;
            }
            uint32_t chunk = num_tokens - idx;
            if (chunk > kPleChunkMax) chunk = kPleChunkMax;
            int is_last_chunk = (idx + chunk == num_tokens);
            id<MTLBuffer> ple_tok_dst = is_gemma4_ple ? ((slot == 0u) ? m.bufPleTokBatch : m.bufPleTokBatchB) : nil;
            MTLCommandBufferDescriptor* cbd = [[MTLCommandBufferDescriptor alloc] init];
            cbd.retainedReferences = NO;
            cbd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
            id<MTLCommandBuffer> cmd = [m.queue commandBufferWithDescriptor:cbd];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setLabel:@"q4_prefill_start"];
            if (encode_prefill_chunk_ex_buf(
                    &cmd, &enc, m, token_ids + idx, chunk, start_pos + idx,
                    is_last_chunk && (out_last_logits != NULL),
                    is_last_chunk && (out_last_argmax != NULL),
                    0, NULL, NULL, 0u,
                    ple_tok_batch + (size_t)idx * total_ple,
                    NULL,
                    ple_tok_dst
                ) != 0) {
                if (enc) [enc endEncoding];
                if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                [m unlockModel];
                return -1;
            }
            if (m.encodeError) {
                if (enc) [enc endEncoding];
                if (inflight[slot ^ 1u] != nil) [inflight[slot ^ 1u] waitUntilCompleted];
                fprintf(stderr, "[prism_hal_metal] prefill: encodeError set during chunk (num_tokens=%u)\n", num_tokens);
                [m unlockModel];
                return -1;
            }
            [enc endEncoding];
            [cmd commit];
            inflight[slot] = cmd;
            slot ^= 1u;
            idx += chunk;
        }
        for (uint32_t s = 0u; s < 2u; ++s) {
            id<MTLCommandBuffer> cb = inflight[slot];
            inflight[slot] = nil;
            slot ^= 1u;
            if (prism_wait_prefill_cb(cb, "prefill_tokens_ple") != 0) {
                id<MTLCommandBuffer> rem_cb = inflight[slot];
                if (rem_cb != nil) [rem_cb waitUntilCompleted];
                [m unlockModel];
                return -1;
            }
        }
        if (out_last_logits) {
            memcpy(out_last_logits, [m.bufLogits contents], (size_t)m.cfg.vocab_size * sizeof(float));
        }
        if (out_last_argmax) {
            *out_last_argmax = *(const uint32_t*)[m.bufArgmax contents];
        }
        [m unlockModel];
        return 0;
    }
}

#import "metal_runtime_async_kv.h"
#import "metal_runtime_batch_decode.h"

int prism_metal_ensure_qwen4_batch_buffers_locked(PrismMetalGraphModel* m, uint32_t batch_size) {
    return ensure_qwen4_batch_buffers_locked(m, batch_size);
}

void prism_metal_encode_q4_hc_read_batch(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> hc_norm,
    id<MTLBuffer> hc_down_f16,
    id<MTLBuffer> hc_up_f16,
    id<MTLBuffer> hc_inj_f16,
    id<MTLBuffer> out_raw,
    id<MTLBuffer> out_wht,
    uint32_t wht_block,
    uint32_t write_raw,
    int pre_normed,
    uint32_t batch_size
) {
    encode_q4_hc_read_batch(enc, m, hc_norm, hc_down_f16, hc_up_f16, hc_inj_f16, out_raw, out_wht, wht_block, write_raw, pre_normed, batch_size);
}

