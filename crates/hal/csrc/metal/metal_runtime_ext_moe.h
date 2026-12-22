#ifndef PRISM_HAL_METAL_RUNTIME_EXT_MOE_H
#define PRISM_HAL_METAL_RUNTIME_EXT_MOE_H

#import "metal_common.h"
#import "metal_quant_desc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t prism_ggml_block_elems_25(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0u:  /* F32 */
        case 1u:  /* F16 */
        case 30u: /* BF16 */
            return 1u;
        case 2u:  /* Q4_0 */
        case 3u:  /* Q4_1 */
        case 6u:  /* Q5_0 */
        case 7u:  /* Q5_1 */
        case 8u:  /* Q8_0 */
        case 20u: /* IQ4_NL */
        case 39u: /* MXFP4 */
            return 32u;
        case 10u: /* Q2_K */
        case 11u: /* Q3_K */
        case 12u: /* Q4_K */
        case 13u: /* Q5_K */
        case 14u: /* Q6_K */
        case 16u: /* IQ2_XXS */
        case 17u: /* IQ2_XS */
        case 18u: /* IQ3_XXS */
        case 19u: /* IQ1_S */
        case 21u: /* IQ3_S */
        case 22u: /* IQ2_S */
        case 23u: /* IQ4_XS */
        case 29u: /* IQ1_M */
        case 34u: /* TQ1_0 */
        case 35u: /* TQ2_0 */
            return 256u;
        default:
            return 0u;
    }
}

static inline uint32_t prism_ggml_block_bytes_25(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0u:  return 4u;   /* F32 */
        case 1u:
        case 30u: return 2u;   /* F16 / BF16 */
        case 2u:
        case 20u: return 18u;  /* Q4_0 / IQ4_NL */
        case 3u:  return 20u;  /* Q4_1 */
        case 6u:  return 22u;  /* Q5_0 */
        case 7u:  return 24u;  /* Q5_1 */
        case 8u:  return 34u;  /* Q8_0 */
        case 10u: return 84u;  /* Q2_K */
        case 11u: return 110u; /* Q3_K */
        case 12u: return 144u; /* Q4_K */
        case 13u: return 176u; /* Q5_K */
        case 14u: return 210u; /* Q6_K */
        case 16u:
        case 35u: return 66u;  /* IQ2_XXS / TQ2_0 */
        case 17u: return 74u;  /* IQ2_XS */
        case 18u: return 98u;  /* IQ3_XXS */
        case 19u: return 50u;  /* IQ1_S */
        case 21u: return 110u; /* IQ3_S */
        case 22u: return 82u;  /* IQ2_S */
        case 23u: return 136u; /* IQ4_XS */
        case 29u: return 56u;  /* IQ1_M */
        case 34u: return 54u;  /* TQ1_0 */
        case 39u: return 17u;  /* MXFP4 */
        default:  return 0u;
    }
}

static inline int prism_quant_spec_valid_25(PrismMetalQuantSpec spec, size_t in_dim) {
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        uint32_t be = prism_ggml_block_elems_25(spec.ggml_type);
        uint32_t bb = prism_ggml_block_bytes_25(spec.ggml_type);
        return (be > 0u && bb > 0u && in_dim > 0u && (in_dim % be) == 0u) ? 1 : 0;
    }
    return prism_quant_spec_valid(spec, in_dim);
}

static inline size_t prism_quant_row_bytes_25(size_t in_dim, PrismMetalQuantSpec spec) {
    if (spec.mode == PRISM_METAL_QUANT_GGML) {
        uint32_t be = prism_ggml_block_elems_25(spec.ggml_type);
        uint32_t bb = prism_ggml_block_bytes_25(spec.ggml_type);
        if (be == 0u || bb == 0u || (in_dim % be) != 0u) return 0u;
        return (in_dim / be) * bb;
    }
    return prism_quant_row_bytes(in_dim, spec);
}

static inline size_t prism_quant_weight_bytes_spec_25(
    size_t out_dim,
    size_t in_dim,
    PrismMetalQuantSpec spec
) {
    size_t rb = prism_quant_row_bytes_25(in_dim, spec);
    return out_dim * rb;
}

typedef struct PrismMetalExtMoeState {
    uint64_t* lru_keys;
    int32_t* lru_prev;
    int32_t* lru_next;
    uint64_t* lru_pin_step;
    uint64_t* slot_gate_off;
    uint64_t* slot_up_off;
    uint64_t* slot_down_off;
    uint32_t* slot_gate_type;
    uint32_t* slot_up_type;
    uint32_t* slot_down_type;
    uint32_t* slot_gate_rb;
    uint32_t* slot_up_rb;
    uint32_t* slot_down_rb;
    int32_t* hash_buckets;
    int32_t* hash_next;
    uint32_t hash_mask;
    int32_t lru_head;
    int32_t lru_tail;
    uint64_t step_seq;
    uint32_t pool_alloc_slots;
    uint32_t scratch_pairs_cap;
    uint8_t* h_pair_done;
    uint32_t* h_active_slots;
    C_MetalExtSlotDesc* h_descs;
    uint32_t scratch_slots_cap;
    uint32_t* h_miss_eids;
    int32_t* h_miss_slots;
    PrismExternalExpertSlice* h_slices;
} PrismMetalExtMoeState;

static inline size_t prism_ext_moe_align256(size_t v) {
    return (v + 255u) & ~(size_t)255u;
}

static inline uint32_t prism_ext_hash_key(uint64_t key, uint32_t mask) {
    uint64_t x = key ^ (key >> 33);
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x & mask;
}

static inline int32_t prism_ext_hash_find(const PrismMetalExtMoeState* st, uint64_t key) {
    uint32_t b = prism_ext_hash_key(key, st->hash_mask);
    int32_t cur = st->hash_buckets[b];
    while (cur >= 0) {
        if (st->lru_keys[cur] == key) return cur;
        cur = st->hash_next[cur];
    }
    return -1;
}

static inline void prism_ext_hash_insert(PrismMetalExtMoeState* st, int32_t slot, uint64_t key) {
    uint32_t b = prism_ext_hash_key(key, st->hash_mask);
    st->hash_next[slot] = st->hash_buckets[b];
    st->hash_buckets[b] = slot;
}

static inline void prism_ext_hash_remove(PrismMetalExtMoeState* st, int32_t slot, uint64_t key) {
    uint32_t b = prism_ext_hash_key(key, st->hash_mask);
    int32_t prev = -1;
    int32_t cur = st->hash_buckets[b];
    while (cur >= 0) {
        if (cur == slot) {
            if (prev < 0) {
                st->hash_buckets[b] = st->hash_next[cur];
            } else {
                st->hash_next[prev] = st->hash_next[cur];
            }
            st->hash_next[cur] = -1;
            return;
        }
        prev = cur;
        cur = st->hash_next[cur];
    }
}

static inline void prism_ext_lru_touch(PrismMetalExtMoeState* st, int32_t slot) {
    if (st->lru_head == slot) return;
    int32_t p = st->lru_prev[slot];
    int32_t n = st->lru_next[slot];
    if (p >= 0) st->lru_next[p] = n;
    if (n >= 0) st->lru_prev[n] = p;
    if (st->lru_tail == slot) st->lru_tail = p;
    st->lru_prev[slot] = -1;
    st->lru_next[slot] = st->lru_head;
    if (st->lru_head >= 0) st->lru_prev[st->lru_head] = slot;
    st->lru_head = slot;
    if (st->lru_tail < 0) st->lru_tail = slot;
}

static inline int32_t prism_ext_lru_pick_unpinned_tail(
    const PrismMetalExtMoeState* st,
    uint64_t cur_pin
) {
    int32_t cur = st->lru_tail;
    while (cur >= 0) {
        if (st->lru_pin_step[cur] != cur_pin) return cur;
        cur = st->lru_prev[cur];
    }
    return -1;
}

static inline void prism_ext_moe_reset_cache_slots(
    PrismMetalExtMoeState* st,
    uint32_t num_slots
) {
    if (!st || num_slots == 0u) return;
    uint32_t num_buckets = st->hash_mask + 1u;
    for (uint32_t b = 0u; b < num_buckets; ++b) st->hash_buckets[b] = -1;
    for (uint32_t i = 0u; i < num_slots; ++i) {
        st->lru_keys[i] = UINT64_MAX;
        st->lru_pin_step[i] = 0ULL;
        st->hash_next[i] = -1;
        st->lru_prev[i] = (i > 0u) ? (int32_t)(i - 1u) : -1;
        st->lru_next[i] = (i + 1u < num_slots) ? (int32_t)(i + 1u) : -1;
    }
    st->lru_head = 0;
    st->lru_tail = (int32_t)(num_slots - 1u);
    st->step_seq = 0ULL;
}

static inline void prism_ext_moe_free_model_state(PrismMetalGraphModel* m) {
    if (!m) return;
    PrismMetalExtMoeState* st = (PrismMetalExtMoeState*)m.extMoeState;
    if (st) {
        free(st->lru_keys);
        free(st->lru_prev);
        free(st->lru_next);
        free(st->lru_pin_step);
        free(st->slot_gate_off);
        free(st->slot_up_off);
        free(st->slot_down_off);
        free(st->slot_gate_type);
        free(st->slot_up_type);
        free(st->slot_down_type);
        free(st->slot_gate_rb);
        free(st->slot_up_rb);
        free(st->slot_down_rb);
        free(st->hash_buckets);
        free(st->hash_next);
        free(st->h_pair_done);
        free(st->h_active_slots);
        free(st->h_descs);
        free(st->h_miss_eids);
        free(st->h_miss_slots);
        free(st->h_slices);
        free(st);
        m.extMoeState = NULL;
    }
    m.extPoolBuf = nil;
    m.bufExtDescs = nil;
    m.bufLookaheadTopIdx = nil;
    m.bufLookaheadTopW = nil;
    m.bufLookaheadLogits = nil;
    m.extPoolNumSlots = 0u;
    m.extDescsCap = 0u;
    m.extMoeFetchFn = NULL;
    m.extMoeReleaseFn = NULL;
    m.extMoePrefetchAsyncFn = NULL;
    m.extMoeProviderFlags = 0u;
    m.extMoeUserCtx = NULL;
}

static inline int prism_ext_moe_ensure_scratch_slots(
    PrismMetalExtMoeState* st,
    uint32_t slots_needed
) {
    if (st->scratch_slots_cap >= slots_needed) return 1;
    uint32_t* eids = (uint32_t*)realloc(st->h_miss_eids, (size_t)slots_needed * sizeof(uint32_t));
    if (!eids) return 0;
    st->h_miss_eids = eids;
    int32_t* mslots = (int32_t*)realloc(st->h_miss_slots, (size_t)slots_needed * sizeof(int32_t));
    if (!mslots) return 0;
    st->h_miss_slots = mslots;
    PrismExternalExpertSlice* sls = (PrismExternalExpertSlice*)realloc(
        st->h_slices, (size_t)slots_needed * sizeof(PrismExternalExpertSlice));
    if (!sls) return 0;
    st->h_slices = sls;
    st->scratch_slots_cap = slots_needed;
    return 1;
}

static inline int prism_ext_moe_alloc_pool(
    PrismMetalGraphModel* m,
    id<MTLDevice> dev,
    uint32_t total_model_experts,
    uint32_t top_k,
    size_t max_gate,
    size_t max_up,
    size_t max_down
) {
    if (!m || !dev || total_model_experts == 0u || top_k == 0u) return 0;
    size_t slot_bytes = max_gate + max_up + max_down;
    if (slot_bytes == 0u) return 0;

    uint64_t rec_ws = (uint64_t)[dev recommendedMaxWorkingSetSize];
    uint64_t cur_alloc = (uint64_t)[dev currentAllocatedSize];
    // Respect already-allocated dense/KV buffers and keep >= 25% of working set free for
    // macOS desktop/system headroom (default cap 10 GiB; override via PRISM_EXT_MOE_POOL_MIB).
    uint64_t default_cap = 10ULL * 1024ULL * 1024ULL * 1024ULL;
    const char* env_mib = getenv("PRISM_EXT_MOE_POOL_MIB");
    if (env_mib && env_mib[0] != '\0') {
        unsigned long long mib = strtoull(env_mib, NULL, 10);
        if (mib >= 256ULL) {
            default_cap = (uint64_t)mib * 1024ULL * 1024ULL;
        }
    }
    uint64_t os_headroom = (rec_ws > 0ULL) ? (rec_ws / 4ULL) : (4ULL * 1024ULL * 1024ULL * 1024ULL);
    uint64_t avail_ws = (rec_ws > cur_alloc + os_headroom)
        ? (rec_ws - cur_alloc - os_headroom)
        : (uint64_t)slot_bytes * (uint64_t)top_k;
    uint64_t ws_cap = (rec_ws > 0ULL) ? ((avail_ws * 60ULL) / 100ULL) : default_cap;
    uint64_t max_buf = (uint64_t)[dev maxBufferLength];
    uint64_t guard = 64ULL * 1024ULL * 1024ULL;
    uint64_t buf_cap = (max_buf > guard) ? (max_buf - guard) : max_buf;
    uint64_t cap_bytes = ws_cap;
    if (default_cap < cap_bytes) cap_bytes = default_cap;
    if (buf_cap > 0ULL && buf_cap < cap_bytes) cap_bytes = buf_cap;
    uint64_t min_pool = (uint64_t)slot_bytes * (uint64_t)top_k;
    if (cap_bytes < min_pool) cap_bytes = min_pool;
    if (buf_cap > 0ULL && cap_bytes > buf_cap) return 0;

    uint64_t model_need = (total_model_experts > cap_bytes / (uint64_t)slot_bytes)
        ? cap_bytes
        : ((uint64_t)total_model_experts * (uint64_t)slot_bytes);
    uint64_t target_bytes = (model_need < cap_bytes) ? model_need : cap_bytes;

    uint32_t floor_slots = (top_k > 8u) ? top_k : 8u;
    uint64_t max_slots_cap = (buf_cap > 0ULL) ? (buf_cap / (uint64_t)slot_bytes) : (uint64_t)floor_slots;
    if (max_slots_cap < (uint64_t)top_k) return 0;

    uint32_t num_slots = (uint32_t)(target_bytes / (uint64_t)slot_bytes);
    if (num_slots < floor_slots) {
        num_slots = ((uint64_t)floor_slots <= max_slots_cap) ? floor_slots : (uint32_t)max_slots_cap;
    }

    id<MTLBuffer> pool = nil;
    while (num_slots >= top_k) {
        size_t alloc_len = (size_t)num_slots * slot_bytes;
        pool = [dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (pool) break;
        if (num_slots == top_k) break;
        uint32_t next_slots = num_slots / 2u;
        if (next_slots < floor_slots && num_slots > floor_slots) {
            next_slots = floor_slots;
        } else if (next_slots < top_k) {
            next_slots = top_k;
        }
        if (next_slots >= num_slots) break;
        num_slots = next_slots;
    }
    if (!pool || num_slots < top_k) return 0;

    uint32_t hash_pow2 = 16u;
    uint32_t want_buckets = num_slots * 2u;
    while (hash_pow2 < want_buckets && hash_pow2 < (1u << 24)) hash_pow2 <<= 1u;

    PrismMetalExtMoeState* st = (PrismMetalExtMoeState*)calloc(1u, sizeof(PrismMetalExtMoeState));
    if (!st) return 0;
    st->lru_keys = (uint64_t*)malloc((size_t)num_slots * sizeof(uint64_t));
    st->lru_prev = (int32_t*)malloc((size_t)num_slots * sizeof(int32_t));
    st->lru_next = (int32_t*)malloc((size_t)num_slots * sizeof(int32_t));
    st->lru_pin_step = (uint64_t*)calloc((size_t)num_slots, sizeof(uint64_t));
    st->slot_gate_off = (uint64_t*)calloc((size_t)num_slots, sizeof(uint64_t));
    st->slot_up_off = (uint64_t*)calloc((size_t)num_slots, sizeof(uint64_t));
    st->slot_down_off = (uint64_t*)calloc((size_t)num_slots, sizeof(uint64_t));
    st->slot_gate_type = (uint32_t*)calloc((size_t)num_slots, sizeof(uint32_t));
    st->slot_up_type = (uint32_t*)calloc((size_t)num_slots, sizeof(uint32_t));
    st->slot_down_type = (uint32_t*)calloc((size_t)num_slots, sizeof(uint32_t));
    st->slot_gate_rb = (uint32_t*)calloc((size_t)num_slots, sizeof(uint32_t));
    st->slot_up_rb = (uint32_t*)calloc((size_t)num_slots, sizeof(uint32_t));
    st->slot_down_rb = (uint32_t*)calloc((size_t)num_slots, sizeof(uint32_t));
    st->hash_buckets = (int32_t*)malloc((size_t)hash_pow2 * sizeof(int32_t));
    st->hash_next = (int32_t*)malloc((size_t)num_slots * sizeof(int32_t));
    st->hash_mask = hash_pow2 - 1u;
    st->pool_alloc_slots = num_slots;

    if (!st->lru_keys || !st->lru_prev || !st->lru_next || !st->lru_pin_step ||
        !st->slot_gate_off || !st->slot_up_off || !st->slot_down_off ||
        !st->slot_gate_type || !st->slot_up_type || !st->slot_down_type ||
        !st->slot_gate_rb || !st->slot_up_rb || !st->slot_down_rb ||
        !st->hash_buckets || !st->hash_next ||
        !prism_ext_moe_ensure_scratch_slots(st, num_slots)) {
        m.extMoeState = st;
        prism_ext_moe_free_model_state(m);
        return 0;
    }
    prism_ext_moe_reset_cache_slots(st, num_slots);

    uint32_t init_descs = (top_k * 8u > 64u) ? (top_k * 8u) : 64u;
    id<MTLBuffer> desc_buf = [dev newBufferWithLength:(size_t)init_descs * sizeof(C_MetalExtSlotDesc)
                                             options:MTLResourceStorageModeShared];
    size_t ne_la = (m.cfg.moe_num_experts > 0u) ? (size_t)m.cfg.moe_num_experts : 1u;
    id<MTLBuffer> la_idx = [dev newBufferWithLength:(size_t)top_k * sizeof(uint32_t)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> la_w = [dev newBufferWithLength:(size_t)top_k * sizeof(float)
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> la_log = [dev newBufferWithLength:ne_la * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    if (!desc_buf || !la_idx || !la_w || !la_log) {
        m.extMoeState = st;
        prism_ext_moe_free_model_state(m);
        return 0;
    }

    m.extPoolBuf = pool;
    m.extPoolNumSlots = num_slots;
    m.extSlotGateBytes = max_gate;
    m.extSlotUpBytes = max_up;
    m.extSlotDownBytes = max_down;
    m.extSlotTotalBytes = slot_bytes;
    m.bufExtDescs = desc_buf;
    m.extDescsCap = init_descs;
    m.bufLookaheadTopIdx = la_idx;
    m.bufLookaheadTopW = la_w;
    m.bufLookaheadLogits = la_log;
    m.extMoeState = st;
    m.hasExtTieredMoe = YES;

    fprintf(
        stderr,
        "prism-hal-metal: external tiered MoE UMA pool slots=%u slot_bytes=%zu total_mib=%.2f\n",
        num_slots,
        slot_bytes,
        (double)((uint64_t)num_slots * (uint64_t)slot_bytes) / (1024.0 * 1024.0)
    );
    return 1;
}

static inline int prism_ext_moe_ensure_batch_buffers_locked(
    PrismMetalGraphModel* m,
    uint32_t batch_size
) {
    PrismMetalModelConfig c = m.cfg;
    PrismMetalExtMoeState* st = (PrismMetalExtMoeState*)m.extMoeState;
    if (!st || c.moe_num_experts == 0u || c.moe_top_k == 0u || batch_size == 0u) return 0;

    size_t h = c.hidden_size;
    size_t mi = c.moe_inter_dim;
    size_t ne = c.moe_num_experts;
    size_t tk = c.moe_top_k;
    size_t pairs = (size_t)batch_size * tk;

    id<MTLDevice> dev = m.extPoolBuf ? [m.extPoolBuf device] : [m.bufX device];
    if (!dev) return 0;

    size_t need_idx = pairs * sizeof(uint32_t);
    size_t need_w = pairs * sizeof(float);
    size_t need_act = pairs * mi * sizeof(float);
    size_t need_out = (size_t)batch_size * h * sizeof(float);
    size_t need_log = (size_t)batch_size * ne * sizeof(float);
    size_t need_descs = pairs * sizeof(C_MetalExtSlotDesc);

    if (!m.bufMoeTopIdx || [m.bufMoeTopIdx length] < need_idx) {
        m.bufMoeTopIdx = [dev newBufferWithLength:need_idx options:MTLResourceStorageModeShared];
        if (!m.bufMoeTopIdx) return 0;
    }
    if (!m.bufMoeTopW || [m.bufMoeTopW length] < need_w) {
        m.bufMoeTopW = [dev newBufferWithLength:need_w options:MTLResourceStorageModeShared];
        if (!m.bufMoeTopW) return 0;
    }
    if (!m.bufMoeAct || [m.bufMoeAct length] < need_act) {
        m.bufMoeAct = [dev newBufferWithLength:need_act options:MTLResourceStorageModeShared];
        if (!m.bufMoeAct) return 0;
    }
    if (!m.bufMoeOut || [m.bufMoeOut length] < need_out) {
        m.bufMoeOut = [dev newBufferWithLength:need_out options:MTLResourceStorageModeShared];
        if (!m.bufMoeOut) return 0;
    }
    if (!m.bufMoeH1 || [m.bufMoeH1 length] < need_out) {
        m.bufMoeH1 = [dev newBufferWithLength:need_out options:MTLResourceStorageModeShared];
        if (!m.bufMoeH1) return 0;
    }
    if (!m.bufMoeRouterIn || [m.bufMoeRouterIn length] < need_out) {
        m.bufMoeRouterIn = [dev newBufferWithLength:need_out options:MTLResourceStorageModeShared];
        if (!m.bufMoeRouterIn) return 0;
    }
    if (!m.bufMoeRouterLogits || [m.bufMoeRouterLogits length] < need_log) {
        m.bufMoeRouterLogits = [dev newBufferWithLength:need_log options:MTLResourceStorageModeShared];
        if (!m.bufMoeRouterLogits) return 0;
    }
    if (!m.bufExtDescs || [m.bufExtDescs length] < need_descs) {
        m.bufExtDescs = [dev newBufferWithLength:need_descs options:MTLResourceStorageModeShared];
        if (!m.bufExtDescs) return 0;
        m.extDescsCap = (uint32_t)pairs;
    }
    if (st->scratch_pairs_cap < pairs) {
        uint8_t* done = (uint8_t*)realloc(st->h_pair_done, pairs * sizeof(uint8_t));
        if (!done) return 0;
        st->h_pair_done = done;
        uint32_t* aslots = (uint32_t*)realloc(st->h_active_slots, pairs * sizeof(uint32_t));
        if (!aslots) return 0;
        st->h_active_slots = aslots;
        C_MetalExtSlotDesc* descs = (C_MetalExtSlotDesc*)realloc(st->h_descs, need_descs);
        if (!descs) return 0;
        st->h_descs = descs;
        st->scratch_pairs_cap = (uint32_t)pairs;
    }
    if (!prism_ext_moe_ensure_scratch_slots(st, m.extPoolNumSlots)) return 0;
    return 1;
}

static inline int prism_ext_moe_fetch_and_populate_wave(
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    PrismMetalExtMoeState* st,
    uint32_t layer_idx,
    uint32_t miss_cnt
) {
    if (miss_cnt == 0u) return 0;
    if (!m.extMoeFetchFn) return -1;
    if (m.extMoeFetchFn(m.extMoeUserCtx, layer_idx, st->h_miss_eids, miss_cnt, st->h_slices) != 0) {
        for (uint32_t i = 0u; i < miss_cnt; ++i) {
            int32_t s = st->h_miss_slots[i];
            if (s >= 0 && st->lru_keys[s] != UINT64_MAX) {
                prism_ext_hash_remove(st, s, st->lru_keys[s]);
                st->lru_keys[s] = UINT64_MAX;
                st->lru_pin_step[s] = 0ULL;
            }
        }
        return -1;
    }

    uint32_t h = m.cfg.hidden_size;
    uint32_t mi = m.cfg.moe_inter_dim;
    uint32_t split = (lb.moeSplitGateUp != 0u) ? 1u : 0u;
    size_t g_rows = split ? (size_t)mi : (size_t)(2u * mi);
    uint8_t* pool_base = (uint8_t*)[m.extPoolBuf contents];
    if (!pool_base) {
        if (m.extMoeReleaseFn) m.extMoeReleaseFn(m.extMoeUserCtx);
        return -1;
    }

    int failed = 0;
    for (uint32_t i = 0u; i < miss_cnt; ++i) {
        const PrismExternalExpertSlice* sl = &st->h_slices[i];
        int32_t s = st->h_miss_slots[i];
        if (!sl->gate_ptr || !sl->down_ptr || (split && !sl->up_ptr) || s < 0) {
            failed = 1;
            break;
        }
        PrismMetalQuantSpec gspec = { PRISM_METAL_QUANT_GGML, sl->gate_ggml_type };
        PrismMetalQuantSpec uspec = { PRISM_METAL_QUANT_GGML, split ? sl->up_ggml_type : sl->gate_ggml_type };
        PrismMetalQuantSpec dspec = { PRISM_METAL_QUANT_GGML, sl->down_ggml_type };
        size_t grb = prism_quant_row_bytes_25(h, gspec);
        size_t urb = split ? prism_quant_row_bytes_25(h, uspec) : 0u;
        size_t drb = prism_quant_row_bytes_25(mi, dspec);
        size_t gb = grb * g_rows;
        size_t ub = split ? (urb * (size_t)mi) : 0u;
        size_t db = drb * (size_t)h;
        if (gb == 0u || db == 0u || (split && ub == 0u) ||
            sl->gate_bytes < gb || sl->down_bytes < db || (split && sl->up_bytes < ub)) {
            failed = 1;
            break;
        }
        size_t ga = prism_ext_moe_align256(gb);
        size_t ua = split ? prism_ext_moe_align256(ub) : 0u;
        size_t da = prism_ext_moe_align256(db);
        if (ga + ua + da > m.extSlotTotalBytes) {
            failed = 1;
            break;
        }
        size_t slot_off = (size_t)s * m.extSlotTotalBytes;
        uint8_t* dst = pool_base + slot_off;
        memcpy(dst, sl->gate_ptr, gb);
        if (split) memcpy(dst + ga, sl->up_ptr, ub);
        memcpy(dst + ga + ua, sl->down_ptr, db);

        st->slot_gate_off[s] = (uint64_t)slot_off;
        st->slot_up_off[s] = split ? (uint64_t)(slot_off + ga) : (uint64_t)slot_off;
        st->slot_down_off[s] = (uint64_t)(slot_off + ga + ua);
        st->slot_gate_type[s] = sl->gate_ggml_type;
        st->slot_up_type[s] = split ? sl->up_ggml_type : sl->gate_ggml_type;
        st->slot_down_type[s] = sl->down_ggml_type;
        st->slot_gate_rb[s] = (uint32_t)grb;
        st->slot_up_rb[s] = split ? (uint32_t)urb : (uint32_t)grb;
        st->slot_down_rb[s] = (uint32_t)drb;
    }

    if (m.extMoeReleaseFn) m.extMoeReleaseFn(m.extMoeUserCtx);
    if (failed) {
        for (uint32_t i = 0u; i < miss_cnt; ++i) {
            int32_t s = st->h_miss_slots[i];
            if (s >= 0 && st->lru_keys[s] != UINT64_MAX) {
                prism_ext_hash_remove(st, s, st->lru_keys[s]);
                st->lru_keys[s] = UINT64_MAX;
                st->lru_pin_step[s] = 0ULL;
            }
        }
        return -1;
    }
    return 0;
}

static inline int exec_external_tiered_moe_after_router(
    id<MTLCommandBuffer> cmd_router,
    id<MTLCommandBuffer> cmd_shared,
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t layer_idx,
    id<MTLBuffer> moe_gu_in,
    id<MTLBuffer> out_buf,
    uint32_t eff_act,
    uint32_t batch_size,
    int has_lookahead
) {
    if (!cmd_router || !io_cmd || !io_enc || !m || !lb) {
        if (cmd_router) [cmd_router waitUntilCompleted];
        if (cmd_shared) [cmd_shared waitUntilCompleted];
        return -1;
    }

    [cmd_router waitUntilCompleted];
    if ([cmd_router status] != MTLCommandBufferStatusCompleted) {
        if (cmd_shared) [cmd_shared waitUntilCompleted];
        return -1;
    }

    id<MTLCommandQueue> q = [cmd_router commandQueue];
    if (!q) {
        if (cmd_shared) [cmd_shared waitUntilCompleted];
        return -1;
    }

    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t mi = c.moe_inter_dim;
    uint32_t tk = c.moe_top_k;
    uint32_t ne = c.moe_num_experts;
    PrismMetalExtMoeState* st = (PrismMetalExtMoeState*)m.extMoeState;
    size_t total_pairs = (size_t)batch_size * (size_t)tk;
    const uint32_t* h_top_idx = (const uint32_t*)[m.bufMoeTopIdx contents];
    if (!st || !h_top_idx || st->scratch_pairs_cap < total_pairs) {
        if (cmd_shared) [cmd_shared waitUntilCompleted];
        return -1;
    }

    for (size_t i = 0u; i < total_pairs; ++i) {
        if (h_top_idx[i] >= ne) {
            if (cmd_shared) [cmd_shared waitUntilCompleted];
            return -1;
        }
        st->h_pair_done[i] = 0u;
    }

    id<MTLBuffer> iq_buf = (m.iqTableBuf ?: g_iq_table_buf ?: m.dummyBias);
    uint32_t num_slots = m.extPoolNumSlots;
    size_t remaining = total_pairs;
    uint32_t wave_idx = 0u;

    id<MTLCommandBuffer> next_cmd = [q commandBufferWithUnretainedReferences];
    if (!next_cmd) {
        if (cmd_shared) [cmd_shared waitUntilCompleted];
        return -1;
    }
    id<MTLComputeCommandEncoder> next_enc = [next_cmd computeCommandEncoder];
    if (!next_enc) {
        if (cmd_shared) [cmd_shared waitUntilCompleted];
        return -1;
    }

    while (remaining > 0u) {
        uint64_t cur_pin = ++st->step_seq;
        uint32_t wave_unique = 0u;
        uint32_t miss_cnt = 0u;

        for (size_t i = 0u; i < total_pairs; ++i) {
            st->h_active_slots[i] = UINT32_MAX;
            if (st->h_pair_done[i] != 0u) continue;
            uint32_t eid = h_top_idx[i];
            uint64_t key = (((uint64_t)layer_idx) << 32) | (uint64_t)eid;
            int32_t slot = prism_ext_hash_find(st, key);
            if (slot >= 0) {
                if (st->lru_pin_step[slot] == cur_pin) {
                    prism_ext_lru_touch(st, slot);
                    st->h_active_slots[i] = (uint32_t)slot;
                    st->h_pair_done[i] = 1u;
                    --remaining;
                } else if (wave_unique < num_slots) {
                    st->lru_pin_step[slot] = cur_pin;
                    prism_ext_lru_touch(st, slot);
                    ++wave_unique;
                    st->h_active_slots[i] = (uint32_t)slot;
                    st->h_pair_done[i] = 1u;
                    --remaining;
                }
            } else if (wave_unique < num_slots) {
                int32_t victim = prism_ext_lru_pick_unpinned_tail(st, cur_pin);
                if (victim < 0) {
                    [next_enc endEncoding];
                    if (cmd_shared) [cmd_shared waitUntilCompleted];
                    return -1;
                }
                if (st->lru_keys[victim] != UINT64_MAX) {
                    prism_ext_hash_remove(st, victim, st->lru_keys[victim]);
                }
                st->lru_keys[victim] = key;
                st->lru_pin_step[victim] = cur_pin;
                prism_ext_hash_insert(st, victim, key);
                prism_ext_lru_touch(st, victim);
                st->h_miss_eids[miss_cnt] = eid;
                st->h_miss_slots[miss_cnt] = victim;
                ++miss_cnt;
                ++wave_unique;
                st->h_active_slots[i] = (uint32_t)victim;
                st->h_pair_done[i] = 1u;
                --remaining;
            }
        }

        if (m.extMoePrefetchAsyncFn != NULL) {
            if (miss_cnt > 0u) {
                (void)m.extMoePrefetchAsyncFn(m.extMoeUserCtx, layer_idx, st->h_miss_eids, miss_cnt, 0u);
            }
            if (wave_idx == 0u && has_lookahead && lb.nextExtMoeLayerIdx != UINT32_MAX &&
                lb.nextExtMoeLayerIdx < c.num_layers && m.bufLookaheadTopIdx != nil) {
                const uint32_t* h_la_idx = (const uint32_t*)[m.bufLookaheadTopIdx contents];
                uint32_t la_ids[16];
                uint32_t n_la = 0u;
                uint32_t la_limit = (tk < 16u) ? tk : 16u;
                uint32_t next_l = lb.nextExtMoeLayerIdx;
                if (h_la_idx) {
                    for (uint32_t k = 0u; k < la_limit; ++k) {
                        uint32_t eid = h_la_idx[k];
                        if (eid >= ne) continue;
                        int dup = 0;
                        for (uint32_t j = 0u; j < n_la; ++j) {
                            if (la_ids[j] == eid) { dup = 1; break; }
                        }
                        if (dup) continue;
                        uint64_t la_key = (((uint64_t)next_l) << 32) | (uint64_t)eid;
                        if (prism_ext_hash_find(st, la_key) >= 0) continue;
                        la_ids[n_la++] = eid;
                    }
                }
                if (n_la > 0u) {
                    (void)m.extMoePrefetchAsyncFn(m.extMoeUserCtx, next_l, la_ids, n_la, 1u);
                }
            }
        }

        if (wave_unique == 0u || prism_ext_moe_fetch_and_populate_wave(m, lb, st, layer_idx, miss_cnt) != 0) {
            [next_enc endEncoding];
            if (cmd_shared) [cmd_shared waitUntilCompleted];
            return -1;
        }

        for (size_t i = 0u; i < total_pairs; ++i) {
            uint32_t s = st->h_active_slots[i];
            if (s == UINT32_MAX) {
                memset(&st->h_descs[i], 0, sizeof(C_MetalExtSlotDesc));
                st->h_descs[i].expert_id = UINT32_MAX;
                continue;
            }
            C_MetalExtSlotDesc d;
            d.gate_off = st->slot_gate_off[s];
            d.up_off = st->slot_up_off[s];
            d.down_off = st->slot_down_off[s];
            d.gate_ggml_type = st->slot_gate_type[s];
            d.up_ggml_type = st->slot_up_type[s];
            d.down_ggml_type = st->slot_down_type[s];
            d.expert_id = h_top_idx[i];
            d.gate_row_bytes = st->slot_gate_rb[s];
            d.up_row_bytes = st->slot_up_rb[s];
            d.down_row_bytes = st->slot_down_rb[s];
            d.pad0 = 0u;
            st->h_descs[i] = d;
        }

        void* dev_descs = [m.bufExtDescs contents];
        if (!dev_descs || [m.bufExtDescs length] < total_pairs * sizeof(C_MetalExtSlotDesc)) {
            [next_enc endEncoding];
            if (cmd_shared) [cmd_shared waitUntilCompleted];
            return -1;
        }
        memcpy(dev_descs, st->h_descs, total_pairs * sizeof(C_MetalExtSlotDesc));

        C_MoeExtParams p_gu = {
            mi, h, tk, batch_size, eff_act,
            lb.moeSplitGateUp ? 1u : 0u,
            lb.moeInterleavedGateUp ? 1u : 0u,
            lb.moeGateBias ? 1u : 0u,
            lb.moeUpBias ? 1u : 0u,
            lb.moeDownBias ? 1u : 0u,
            0u,
            c.swiglu_limit
        };
        [next_enc setComputePipelineState:g_p_moe_ext_gate_up_ggml];
        [next_enc setBuffer:moe_gu_in offset:0 atIndex:0];
        [next_enc setBuffer:m.extPoolBuf offset:0 atIndex:1];
        [next_enc setBuffer:m.bufExtDescs offset:0 atIndex:2];
        [next_enc setBuffer:m.bufMoeAct offset:0 atIndex:3];
        [next_enc setBuffer:(lb.moeGateBias ?: m.dummyBias) offset:0 atIndex:4];
        [next_enc setBuffer:(lb.moeUpBias ?: m.dummyBias) offset:0 atIndex:5];
        [next_enc setBytes:&p_gu length:sizeof(p_gu) atIndex:6];
        [next_enc setBuffer:iq_buf offset:0 atIndex:7];
        [next_enc dispatchThreadgroups:MTLSizeMake((mi + 3u) / 4u, tk, batch_size)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        C_MoeExtParams p_dn = p_gu;
        p_dn.out_dim = h;
        p_dn.in_dim = mi;
        p_dn.add_out = (wave_idx > 0u) ? 1u : 0u;
        [next_enc setComputePipelineState:g_p_moe_ext_down_reduce_ggml];
        [next_enc setBuffer:m.bufMoeAct offset:0 atIndex:0];
        [next_enc setBuffer:m.extPoolBuf offset:0 atIndex:1];
        [next_enc setBuffer:m.bufExtDescs offset:0 atIndex:2];
        [next_enc setBuffer:m.bufMoeTopW offset:0 atIndex:3];
        [next_enc setBuffer:out_buf offset:0 atIndex:4];
        [next_enc setBuffer:(lb.moeDownBias ?: m.dummyBias) offset:0 atIndex:5];
        [next_enc setBytes:&p_dn length:sizeof(p_dn) atIndex:6];
        [next_enc setBuffer:iq_buf offset:0 atIndex:7];
        [next_enc dispatchThreadgroups:MTLSizeMake((h + 3u) / 4u, batch_size, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (remaining > 0u) {
            [next_enc endEncoding];
            [next_cmd commit];
            [next_cmd waitUntilCompleted];
            cmd_shared = nil;
            if ([next_cmd status] != MTLCommandBufferStatusCompleted) {
                return -1;
            }
            next_cmd = [q commandBufferWithUnretainedReferences];
            if (!next_cmd) return -1;
            next_enc = [next_cmd computeCommandEncoder];
            if (!next_enc) return -1;
        }
        ++wave_idx;
    }

    *io_cmd = next_cmd;
    *io_enc = next_enc;
    return 0;
}

static inline int exec_external_tiered_moe_encode(
    id<MTLCommandBuffer> __strong * io_cmd,
    id<MTLComputeCommandEncoder> __strong * io_enc,
    PrismMetalGraphModel* m,
    PrismMetalLayerBuffers* lb,
    uint32_t layer_idx,
    id<MTLBuffer> moe_gu_in,
    id<MTLBuffer> out_buf,
    uint32_t eff_act,
    uint32_t batch_size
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
    [*io_enc endEncoding];
    *io_enc = nil;
    *io_cmd = nil;
    [cmd_router commit];
    return exec_external_tiered_moe_after_router(
        cmd_router, nil, io_cmd, io_enc, m, lb, layer_idx, moe_gu_in, out_buf, eff_act, batch_size, 0);
}

#endif /* PRISM_HAL_METAL_RUNTIME_EXT_MOE_H */
