#ifndef PRISM_HAL_METAL_RUNTIME_SAMPLING_H
#define PRISM_HAL_METAL_RUNTIME_SAMPLING_H

#include "metal_common.h"

static int ensure_sample_buffers_locked(
    PrismMetalGraphModel* m,
    uint32_t req_hist,
    uint32_t req_mask_words
) {
    if (!m.bufSamplePartVals || !m.bufSamplePartIdx || !m.bufSampleOut) {
        return 0;
    }
    if (req_hist > m.sampleHistoryCap || !m.bufSampleHistory) {
        uint32_t new_cap = (m.sampleHistoryCap > 0u) ? m.sampleHistoryCap : 256u;
        while (new_cap < req_hist) {
            if (new_cap > UINT32_MAX / 2u) { new_cap = req_hist; break; }
            new_cap *= 2u;
        }
        id<MTLBuffer> nb = [g_dev newBufferWithLength:(size_t)new_cap * sizeof(uint32_t)
                                             options:MTLResourceStorageModeShared];
        if (!nb) return 0;
        m.bufSampleHistory = nb;
        m.sampleHistoryCap = new_cap;
    }
    if (req_mask_words > m.sampleMaskWords || !m.bufSampleMask) {
        uint32_t new_words = (m.sampleMaskWords > 0u) ? m.sampleMaskWords : 64u;
        while (new_words < req_mask_words) {
            if (new_words > UINT32_MAX / 2u) { new_words = req_mask_words; break; }
            new_words *= 2u;
        }
        id<MTLBuffer> nb = [g_dev newBufferWithLength:(size_t)new_words * sizeof(uint32_t)
                                             options:MTLResourceStorageModeShared];
        if (!nb) return 0;
        m.bufSampleMask = nb;
        m.sampleMaskWords = new_words;
    }
    return 1;
}

static inline void encode_sample_logits(
    id<MTLComputeCommandEncoder> enc,
    PrismMetalGraphModel* m,
    id<MTLBuffer> logits_buf,
    NSUInteger logits_off,
    const PrismMetalSampleParams* params,
    uint32_t eff_mask_words
) {
    C_SampleParams sp = {
        params->rng_seed,
        m.cfg.vocab_size,
        params->temperature,
        params->top_p,
        params->min_p,
        params->top_k,
        params->repetition_penalty,
        params->frequency_penalty,
        params->history_len,
        eff_mask_words,
        0u
    };
    id<MTLBuffer> hist_buf = m.bufSampleHistory ?: m.dummyBias;
    id<MTLBuffer> mask_buf = m.bufSampleMask ?: m.dummyBias;

    [enc setComputePipelineState:g_p_sample_stage1];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:hist_buf offset:0 atIndex:1];
    [enc setBuffer:mask_buf offset:0 atIndex:2];
    [enc setBuffer:m.bufSamplePartVals offset:0 atIndex:3];
    [enc setBuffer:m.bufSamplePartIdx offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(PRISM_METAL_SAMPLE_NUM_TGS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PRISM_METAL_SAMPLE_TG_SIZE, 1, 1)];

    [enc setComputePipelineState:g_p_sample_stage2];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:hist_buf offset:0 atIndex:1];
    [enc setBuffer:mask_buf offset:0 atIndex:2];
    [enc setBuffer:m.bufSamplePartVals offset:0 atIndex:3];
    [enc setBuffer:m.bufSamplePartIdx offset:0 atIndex:4];
    [enc setBuffer:m.bufSampleOut offset:0 atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(PRISM_METAL_SAMPLE_TG_SIZE, 1, 1)];
}

#endif /* PRISM_HAL_METAL_RUNTIME_SAMPLING_H */
