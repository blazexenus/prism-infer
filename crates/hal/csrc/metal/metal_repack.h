#ifndef PRISM_HAL_METAL_REPACK_H
#define PRISM_HAL_METAL_REPACK_H

#include <dispatch/dispatch.h>
#include "metal_common.h"
#include "metal_quant_desc.h"

#define PRISM_REPACK_MAX_TRANSIENT_SCRATCH (64ull * 1024ull * 1024ull)

typedef struct {
    uint64_t orig_ptr;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t ggml_type;
    uint32_t is_inplace;
    __unsafe_unretained id<MTLBuffer> repacked_buf;
} PrismMetalRepackEntry;

@interface PrismMetalRepackState : NSObject
@property (nonatomic, strong) NSMutableArray<id<MTLBuffer>>* buffers;
@property (nonatomic, assign) uint32_t repackedLayerCount;
@property (nonatomic, assign) uint32_t inPlaceCount;
@property (nonatomic, assign) uint64_t repackedBytes;
@property (nonatomic, assign) uint64_t freedBytes;
@property (nonatomic, assign) uint64_t netBytes;
- (void)addEntry:(id<MTLBuffer>)orig
        repacked:(id<MTLBuffer>)repacked
          outDim:(uint32_t)outDim
           inDim:(uint32_t)inDim
        ggmlType:(uint32_t)ggmlType
       isInPlace:(BOOL)isInPlace
       origBytes:(uint64_t)origBytes;
- (id<MTLBuffer>)lookupOrig:(id<MTLBuffer>)orig
                     outDim:(uint32_t)outDim
                      inDim:(uint32_t)inDim
                   ggmlType:(uint32_t)ggmlType;
- (void)clearNonInPlace;
- (void)clearAll;
@end

#ifdef PRISM_METAL_REPACK_IMPL
@implementation PrismMetalRepackState {
    PrismMetalRepackEntry* _entries;
    size_t _count;
    size_t _cap;
}
- (instancetype)init {
    self = [super init];
    if (self) {
        _buffers = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc {
    free(_entries);
    _entries = NULL;
}
- (void)addEntry:(id<MTLBuffer>)orig
        repacked:(id<MTLBuffer>)repacked
          outDim:(uint32_t)outDim
           inDim:(uint32_t)inDim
        ggmlType:(uint32_t)ggmlType
       isInPlace:(BOOL)isInPlace
       origBytes:(uint64_t)origBytes {
    if (!orig || !repacked) return;
    if (_count == _cap) {
        size_t new_cap = (_cap == 0u) ? 64u : (_cap * 2u);
        PrismMetalRepackEntry* next = (PrismMetalRepackEntry*)realloc(
            _entries, new_cap * sizeof(PrismMetalRepackEntry));
        if (!next) return;
        _entries = next;
        _cap = new_cap;
    }
    [_buffers addObject:repacked];
    _entries[_count++] = (PrismMetalRepackEntry){
        (uint64_t)(uintptr_t)(__bridge const void*)orig,
        outDim,
        inDim,
        ggmlType,
        isInPlace ? 1u : 0u,
        repacked
    };
    uint64_t rep_len = (uint64_t)[repacked length];
    _repackedBytes += rep_len;
    if (isInPlace) {
        _inPlaceCount += 1u;
        _freedBytes += origBytes;
        if (rep_len > origBytes) _netBytes += (rep_len - origBytes);
    } else {
        _netBytes += rep_len;
    }
}
- (id<MTLBuffer>)lookupOrig:(id<MTLBuffer>)orig
                     outDim:(uint32_t)outDim
                      inDim:(uint32_t)inDim
                   ggmlType:(uint32_t)ggmlType {
    if (!orig || !_entries || _count == 0u) return nil;
    uint64_t key = (uint64_t)(uintptr_t)(__bridge const void*)orig;
    for (size_t i = 0u; i < _count; ++i) {
        if (_entries[i].orig_ptr == key &&
            _entries[i].out_dim == outDim &&
            _entries[i].in_dim == inDim &&
            _entries[i].ggml_type == ggmlType) {
            return _entries[i].repacked_buf;
        }
    }
    return nil;
}
- (void)clearNonInPlace {
    if (!_entries || _count == 0u) return;
    size_t dst = 0u;
    NSMutableArray<id<MTLBuffer>>* kept = [[NSMutableArray alloc] init];
    uint64_t rep_b = 0ull;
    for (size_t i = 0u; i < _count; ++i) {
        if (_entries[i].is_inplace != 0u) {
            id<MTLBuffer> b = _entries[i].repacked_buf;
            if (b) {
                [kept addObject:b];
                rep_b += (uint64_t)[b length];
            }
            _entries[dst++] = _entries[i];
        }
    }
    _count = dst;
    _buffers = kept;
    _repackedBytes = rep_b;
    _netBytes = (rep_b > _freedBytes) ? (rep_b - _freedBytes) : 0ull;
    if (dst == 0u) {
        _repackedLayerCount = 0u;
        _inPlaceCount = 0u;
        _freedBytes = 0ull;
    }
}
- (void)clearAll {
    free(_entries);
    _entries = NULL;
    _count = 0u;
    _cap = 0u;
    [_buffers removeAllObjects];
    _repackedLayerCount = 0u;
    _inPlaceCount = 0u;
    _repackedBytes = 0ull;
    _freedBytes = 0ull;
    _netBytes = 0ull;
}
@end
#endif /* PRISM_METAL_REPACK_IMPL */

static inline size_t prism_repack_q4k_bytes(uint32_t out_dim, uint32_t in_dim) {
    if (out_dim == 0u || in_dim == 0u || (in_dim & 255u) != 0u) return 0u;
    uint32_t row_tiles = (out_dim + 3u) >> 2;
    uint32_t nb = in_dim >> 8;
    return (size_t)row_tiles * (size_t)nb * 592u;
}

static inline size_t prism_repack_q80_bytes(uint32_t out_dim, uint32_t in_dim) {
    if (out_dim == 0u || in_dim == 0u || (in_dim & 31u) != 0u) return 0u;
    uint32_t row_tiles = (out_dim + 3u) >> 2;
    uint32_t nb = in_dim >> 5;
    uint32_t nb_quad = nb >> 2;
    uint32_t nb_tail = nb & 3u;
    return (size_t)row_tiles * ((size_t)nb_quad * 544u + (size_t)nb_tail * 144u);
}

static inline size_t prism_repack_q6k_bytes(uint32_t out_dim, uint32_t in_dim) {
    if (out_dim == 0u || in_dim == 0u || (in_dim & 255u) != 0u) return 0u;
    uint32_t row_tiles = (out_dim + 3u) >> 2;
    uint32_t nb = in_dim >> 8;
    return (size_t)row_tiles * (size_t)nb * 848u;
}

static inline size_t prism_repack_required_bytes(uint32_t out_dim, uint32_t in_dim, uint32_t ggml_type) {
    if (ggml_type == 12u) return prism_repack_q4k_bytes(out_dim, in_dim);
    if (ggml_type == 8u) return prism_repack_q80_bytes(out_dim, in_dim);
    if (ggml_type == 14u) return prism_repack_q6k_bytes(out_dim, in_dim);
    return 0u;
}

static inline id<MTLBuffer> prism_repack_q4k_streaming(
    id<MTLBuffer> src_buf,
    uint32_t out_dim,
    uint32_t in_dim
) {
    size_t dst_bytes = prism_repack_q4k_bytes(out_dim, in_dim);
    if (!src_buf || dst_bytes == 0u) return nil;
    uint32_t nb = in_dim >> 8;
    size_t src_row_bytes = (size_t)nb * 144u;
    if ([src_buf length] < (size_t)out_dim * src_row_bytes) return nil;

    id<MTLBuffer> dst_buf = [g_dev newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
    if (!dst_buf) return nil;

    const uint8_t* src = (const uint8_t*)[src_buf contents];
    uint8_t* dst = (uint8_t*)[dst_buf contents];
    uint32_t row_tiles = (out_dim + 3u) >> 2;
    size_t tile_bytes = (size_t)nb * 592u;
    /* Keep any transient staging strictly <64 MB; direct row-tile streaming uses stack scratch only. */
    (void)PRISM_REPACK_MAX_TRANSIENT_SCRATCH;
    dispatch_apply((size_t)row_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        uint32_t r0 = (uint32_t)t * 4u;
        uint8_t* dst_tile = dst + t * tile_bytes;
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* dst_blk = dst_tile + (size_t)b * 592u;
            uint32_t dm4[4] = { 0u, 0u, 0u, 0u };
            uint32_t sm4[4][4];
            memset(sm4, 0, sizeof(sm4));
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t row = r0 + r;
                if (row >= out_dim) continue;
                const uint8_t* sb = src + (size_t)row * src_row_bytes + (size_t)b * 144u;
                memcpy(&dm4[r], sb, 4u);
                const uint8_t* scales = sb + 4u;
                uint8_t sc[8], mn[8];
                for (int j = 0; j < 4; ++j) {
                    sc[j] = scales[j] & 63u;
                    mn[j] = scales[j + 4] & 63u;
                }
                for (int j = 4; j < 8; ++j) {
                    sc[j] = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
                    mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
                }
                for (int c = 0; c < 4; ++c) {
                    sm4[c][r] = (uint32_t)sc[2 * c]
                              | ((uint32_t)mn[2 * c] << 8)
                              | ((uint32_t)sc[2 * c + 1] << 16)
                              | ((uint32_t)mn[2 * c + 1] << 24);
                }
            }
            memcpy(dst_blk, dm4, 16u);
            memcpy(dst_blk + 16u, sm4, 64u);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                uint32_t qv[4] = { 0u, 0u, 0u, 0u };
                for (uint32_t r = 0u; r < 4u; ++r) {
                    uint32_t row = r0 + r;
                    if (row < out_dim) {
                        const uint8_t* sb = src + (size_t)row * src_row_bytes + (size_t)b * 144u;
                        memcpy(&qv[r], sb + 16u + (size_t)lane * 4u, 4u);
                    }
                }
                memcpy(dst_blk + 80u + (size_t)lane * 16u, qv, 16u);
            }
        }
    });
    return dst_buf;
}

static inline id<MTLBuffer> prism_repack_q80_streaming(
    id<MTLBuffer> src_buf,
    uint32_t out_dim,
    uint32_t in_dim
) {
    size_t dst_bytes = prism_repack_q80_bytes(out_dim, in_dim);
    if (!src_buf || dst_bytes == 0u) return nil;
    uint32_t nb = in_dim >> 5;
    uint32_t nb_quad = nb >> 2;
    uint32_t nb_tail = nb & 3u;
    size_t src_row_bytes = (size_t)nb * 34u;
    if ([src_buf length] < (size_t)out_dim * src_row_bytes) return nil;

    id<MTLBuffer> dst_buf = [g_dev newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
    if (!dst_buf) return nil;

    const uint8_t* src = (const uint8_t*)[src_buf contents];
    uint8_t* dst = (uint8_t*)[dst_buf contents];
    uint32_t row_tiles = (out_dim + 3u) >> 2;
    size_t tile_bytes = (size_t)nb_quad * 544u + (size_t)nb_tail * 144u;
    dispatch_apply((size_t)row_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        uint32_t r0 = (uint32_t)t * 4u;
        uint8_t* dst_tile = dst + t * tile_bytes;
        for (uint32_t bq = 0u; bq < nb_quad; ++bq) {
            uint8_t* dst_blk = dst_tile + (size_t)bq * 544u;
            uint16_t scales[4][4];
            memset(scales, 0, sizeof(scales));
            for (uint32_t bl = 0u; bl < 4u; ++bl) {
                uint32_t b = bq * 4u + bl;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    uint32_t row = r0 + r;
                    if (row < out_dim) {
                        const uint8_t* sb = src + (size_t)row * src_row_bytes + (size_t)b * 34u;
                        memcpy(&scales[bl][r], sb, 2u);
                    }
                }
            }
            memcpy(dst_blk, scales, 32u);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                uint32_t bl = lane >> 3;
                uint32_t q4 = lane & 7u;
                uint32_t b = bq * 4u + bl;
                uint32_t qv[4] = { 0u, 0u, 0u, 0u };
                for (uint32_t r = 0u; r < 4u; ++r) {
                    uint32_t row = r0 + r;
                    if (row < out_dim) {
                        const uint8_t* sb = src + (size_t)row * src_row_bytes + (size_t)b * 34u;
                        memcpy(&qv[r], sb + 2u + (size_t)q4 * 4u, 4u);
                    }
                }
                memcpy(dst_blk + 32u + (size_t)lane * 16u, qv, 16u);
            }
        }
        uint8_t* dst_tail_base = dst_tile + (size_t)nb_quad * 544u;
        for (uint32_t bt = 0u; bt < nb_tail; ++bt) {
            uint32_t b = (nb_quad << 2) + bt;
            uint8_t* tblk = dst_tail_base + (size_t)bt * 144u;
            uint16_t d_tail[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t row = r0 + r;
                if (row < out_dim) {
                    const uint8_t* sb = src + (size_t)row * src_row_bytes + (size_t)b * 34u;
                    memcpy(&d_tail[r], sb, 2u);
                }
            }
            memcpy(tblk, d_tail, 16u);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                uint8_t qb[4] = { 0u, 0u, 0u, 0u };
                for (uint32_t r = 0u; r < 4u; ++r) {
                    uint32_t row = r0 + r;
                    if (row < out_dim) {
                        const uint8_t* sb = src + (size_t)row * src_row_bytes + (size_t)b * 34u;
                        qb[r] = sb[2u + lane];
                    }
                }
                memcpy(tblk + 16u + (size_t)lane * 4u, qb, 4u);
            }
        }
    });
    return dst_buf;
}

static inline id<MTLBuffer> prism_repack_q6k_streaming(
    id<MTLBuffer> src_buf,
    uint32_t out_dim,
    uint32_t in_dim
) {
    size_t dst_bytes = prism_repack_q6k_bytes(out_dim, in_dim);
    if (!src_buf || dst_bytes == 0u) return nil;
    uint32_t nb = in_dim >> 8;
    size_t src_row_bytes = (size_t)nb * 210u;
    if ([src_buf length] < (size_t)out_dim * src_row_bytes) return nil;

    id<MTLBuffer> dst_buf = [g_dev newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
    if (!dst_buf) return nil;

    const uint8_t* src = (const uint8_t*)[src_buf contents];
    uint8_t* dst = (uint8_t*)[dst_buf contents];
    uint32_t row_tiles = (out_dim + 3u) >> 2;
    size_t tile_bytes = (size_t)nb * 848u;
    dispatch_apply((size_t)row_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
        uint32_t r0 = (uint32_t)t * 4u;
        uint8_t* dst_tile = dst + t * tile_bytes;
        for (uint32_t b = 0u; b < nb; ++b) {
            uint8_t* dst_blk = dst_tile + (size_t)b * 848u;
            uint16_t d4[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
            int8_t sc4[16][4];
            memset(sc4, 0, sizeof(sc4));
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t row = r0 + r;
                if (row >= out_dim) continue;
                const uint8_t* sb = src + (size_t)row * src_row_bytes + (size_t)b * 210u;
                memcpy(&d4[r], sb + 208u, 2u);
                for (uint32_t s = 0u; s < 16u; ++s) {
                    sc4[s][r] = (int8_t)sb[192u + s];
                }
            }
            memcpy(dst_blk, d4, 16u);
            memcpy(dst_blk + 16u, sc4, 64u);
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                uint32_t c = lane >> 3;
                uint32_t t8 = lane & 7u;
                uint32_t half_i = c >> 1;
                uint32_t grp_lo = (c & 1u) * 2u;
                uint32_t grp_hi = grp_lo + 1u;
                uint32_t qlv[4] = { 0u, 0u, 0u, 0u };
                uint16_t qhv[4] = { 0u, 0u, 0u, 0u };
                for (uint32_t r = 0u; r < 4u; ++r) {
                    uint32_t row = r0 + r;
                    if (row >= out_dim) continue;
                    const uint8_t* sb = src + (size_t)row * src_row_bytes + (size_t)b * 210u;
                    const uint8_t* ql_lo_p = sb + (size_t)half_i * 64u;
                    const uint8_t* ql_hi_p = ql_lo_p + 32u;
                    const uint8_t* qh_p = sb + 128u + (size_t)half_i * 32u;
                    uint8_t ql_bytes[4];
                    uint32_t hl[4], hh[4];
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        uint32_t l = t8 * 4u + i;
                        uint8_t qbl = ql_lo_p[l];
                        uint8_t qbh = ql_hi_p[l];
                        uint8_t qhb = qh_p[l];
                        uint8_t lo4_l = (grp_lo >= 2u) ? (uint8_t)(qbl >> 4) : (uint8_t)(qbl & 0x0Fu);
                        uint8_t lo4_h = (grp_hi >= 2u) ? (uint8_t)(qbh >> 4) : (uint8_t)(qbh & 0x0Fu);
                        ql_bytes[i] = (uint8_t)(lo4_l | (uint8_t)(lo4_h << 4));
                        hl[i] = (uint32_t)((qhb >> (grp_lo * 2u)) & 3u);
                        hh[i] = (uint32_t)((qhb >> (grp_hi * 2u)) & 3u);
                    }
                    memcpy(&qlv[r], ql_bytes, 4u);
                    qhv[r] = (uint16_t)(
                          hl[0] | (hl[1] << 2) | (hh[0] << 4) | (hh[1] << 6)
                        | (hl[2] << 8) | (hl[3] << 10) | (hh[2] << 12) | (hh[3] << 14));
                }
                memcpy(dst_blk + 80u + (size_t)lane * 16u, qlv, 16u);
                memcpy(dst_blk + 592u + (size_t)lane * 8u, qhv, 8u);
            }
        }
    });
    return dst_buf;
}

static inline int prism_repack_can_inplace_type(uint32_t ggml_type) {
    if (ggml_type == 12u) {
        return g_p_gemv_q4_k_repacked != nil && g_p_gemm_q4_k_repacked_batch != nil &&
               g_p_gemm_q4_k_repacked_sgmm_bm8 != nil && g_p_gemm_q4_k_repacked_sgmm_bm16 != nil;
    }
    if (ggml_type == 8u) {
        return g_p_gemv_q8_0_repacked != nil && g_p_gemm_q8_0_repacked_batch != nil &&
               g_p_gemm_q8_0_repacked_sgmm_bm8 != nil && g_p_gemm_q8_0_repacked_sgmm_bm16 != nil;
    }
    if (ggml_type == 14u) {
        return g_p_gemv_q6_k_repacked != nil && g_p_gemm_q6_k_repacked_batch != nil &&
               g_p_gemm_q6_k_repacked_sgmm_bm8 != nil && g_p_gemm_q6_k_repacked_sgmm_bm16 != nil;
    }
    return 0;
}

static inline id<MTLBuffer> prism_repack_try_slot_inplace(
    PrismMetalRepackState* st,
    id<MTLBuffer> orig_buf,
    int allow_inplace,
    uint32_t out_dim,
    uint32_t in_dim,
    PrismMetalQuantSpec spec,
    uint64_t budget_bytes,
    int* out_did_repack
) {
    if (!orig_buf || spec.mode != PRISM_METAL_QUANT_GGML) return orig_buf;
    if (spec.ggml_type != 12u && spec.ggml_type != 8u && spec.ggml_type != 14u) return orig_buf;
    if (spec.ggml_type == 14u && (!g_p_gemv_q6_k_repacked || !g_p_gemm_q6_k_repacked_batch)) return orig_buf;
    if ([st lookupOrig:orig_buf outDim:out_dim inDim:in_dim ggmlType:spec.ggml_type] != nil) {
        if (out_did_repack) *out_did_repack = 1;
        return orig_buf;
    }
    size_t req = prism_repack_required_bytes(out_dim, in_dim, spec.ggml_type);
    if (req == 0u) return orig_buf;
    uint64_t orig_len = (uint64_t)[orig_buf length];
    int do_inplace = allow_inplace && prism_repack_can_inplace_type(spec.ggml_type);
    if (budget_bytes > 0ull) {
        if (do_inplace) {
            uint64_t delta = ((uint64_t)req > orig_len) ? ((uint64_t)req - orig_len) : 0ull;
            /* Check both transient peak (single tensor fits budget) and cumulative net growth. */
            if ((uint64_t)req > budget_bytes || (st.netBytes + delta) > budget_bytes) {
                return orig_buf;
            }
        } else if ((st.netBytes + (uint64_t)req) > budget_bytes) {
            return orig_buf;
        }
    }
    id<MTLBuffer> rep = nil;
    if (spec.ggml_type == 12u) {
        rep = prism_repack_q4k_streaming(orig_buf, out_dim, in_dim);
    } else if (spec.ggml_type == 8u) {
        rep = prism_repack_q80_streaming(orig_buf, out_dim, in_dim);
    } else if (spec.ggml_type == 14u) {
        rep = prism_repack_q6k_streaming(orig_buf, out_dim, in_dim);
    }
    if (!rep) return orig_buf;
    if (do_inplace) {
        [st addEntry:rep repacked:rep outDim:out_dim inDim:in_dim ggmlType:spec.ggml_type isInPlace:YES origBytes:orig_len];
        if (out_did_repack) *out_did_repack = 1;
        return rep;
    }
    [st addEntry:orig_buf repacked:rep outDim:out_dim inDim:in_dim ggmlType:spec.ggml_type isInPlace:NO origBytes:0ull];
    if (out_did_repack) *out_did_repack = 1;
    return orig_buf;
}

static inline void prism_repack_disable_locked(PrismMetalGraphModel* m) {
    if (!m) return;
    if (m.repackState) {
        PrismMetalRepackState* st = (PrismMetalRepackState*)m.repackState;
        if (st.inPlaceCount > 0u) {
            [st clearNonInPlace];
            m.weightRepackActive = (st.repackedBytes > 0ull);
            return;
        }
        [st clearAll];
    }
    m.weightRepackActive = NO;
}

static inline void prism_repack_enable_locked(PrismMetalGraphModel* m, float budget_ratio) {
    if (!m || !g_dev) return;
    if (!g_p_gemv_q4_k_repacked || !g_p_gemm_q4_k_repacked_batch ||
        !g_p_gemv_q8_0_repacked || !g_p_gemm_q8_0_repacked_batch) {
        prism_repack_disable_locked(m);
        return;
    }
    PrismMetalRepackState* st = (PrismMetalRepackState*)m.repackState;
    if (!st) {
        st = [[PrismMetalRepackState alloc] init];
        m.repackState = st;
    }
    float ratio = (budget_ratio > 0.0f) ? budget_ratio : 0.50f;
    uint64_t max_ws = (uint64_t)[g_dev recommendedMaxWorkingSetSize];
    uint64_t cur_alloc = (uint64_t)[g_dev currentAllocatedSize];
    uint64_t budget_bytes = 0ull;
    if (max_ws > 0ull) {
        uint64_t ratio_cap = (uint64_t)((double)max_ws * (double)ratio);
        uint64_t free_cap = (max_ws > cur_alloc) ? (max_ws - cur_alloc) : 0ull;
        budget_bytes = st.netBytes + ((ratio_cap < free_cap) ? ratio_cap : free_cap);
        if (budget_bytes == 0ull) budget_bytes = 1ull; /* disallow new allocs if 0 headroom */
    }

    PrismMetalModelConfig c = m.cfg;
    uint32_t h = c.hidden_size;
    uint32_t repacked_layers = 0u;
    id<MTLBuffer> tied_embed = m.embedGgmlW;
    /* Decide whether to repack in-place (freeing each original buffer right after repacking):
     * when keeping duplicate copies would push GPU working set past 50% of recommendedMaxWorkingSetSize,
     * automatically switch to in-place repack so large models (e.g. 31B on 64GB UMA or 8B on 16GB UMA)
     * achieve 100% layer coverage with ~+1% net memory growth and zero macOS UMA swap/compression. */
    uint64_t est_repack_bytes = 0ull;
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        PrismMetalLayerBuffers* lb = m.layers[l];
        if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
            uint32_t q_dim = c.num_q_heads * lb.headDim;
            uint32_t kv_dim = lb.numKvHeads * lb.headDim;
            uint32_t q_out = c.attn_output_gate ? (q_dim * 2u) : q_dim;
            int is_kv_shared = (lb.kvSourceLayer >= 0);
            if (!is_kv_shared && lb.qkvFused && lb.qkvW) {
                est_repack_bytes += prism_repack_required_bytes(q_out + 2u * kv_dim, h, lb.qkvFusedQuant.ggml_type);
            } else {
                if (lb.qW) est_repack_bytes += prism_repack_required_bytes(q_out, h, lb.slotQuants.slots[SLOT_Q].ggml_type);
                if (!is_kv_shared) {
                    if (lb.kW) est_repack_bytes += prism_repack_required_bytes(kv_dim, h, lb.slotQuants.slots[SLOT_K].ggml_type);
                    if (lb.vW) est_repack_bytes += prism_repack_required_bytes(kv_dim, h, lb.slotQuants.slots[SLOT_V].ggml_type);
                }
            }
            if (lb.oW) est_repack_bytes += prism_repack_required_bytes(h, q_dim, lb.slotQuants.slots[SLOT_O].ggml_type);
        } else {
            uint32_t key_dim = c.gdn_num_k_heads * c.gdn_k_head_dim;
            uint32_t value_dim = c.gdn_num_v_heads * c.gdn_v_head_dim;
            uint32_t conv_dim = 2u * key_dim + value_dim;
            if (lb.gdnFused && lb.gdnInAllW) {
                est_repack_bytes += prism_repack_required_bytes(conv_dim + value_dim + 2u * c.gdn_num_v_heads, h, lb.gdnFusedQuant.ggml_type);
            } else {
                if (lb.gdnInQkvW) est_repack_bytes += prism_repack_required_bytes(conv_dim, h, lb.slotQuants.slots[SLOT_GDN_QKV].ggml_type);
                if (lb.gdnInZW) est_repack_bytes += prism_repack_required_bytes(value_dim, h, lb.slotQuants.slots[SLOT_GDN_Z].ggml_type);
                if (lb.gdnInAW) est_repack_bytes += prism_repack_required_bytes(c.gdn_num_v_heads, h, lb.slotQuants.slots[SLOT_GDN_A].ggml_type);
                if (lb.gdnInBW) est_repack_bytes += prism_repack_required_bytes(c.gdn_num_v_heads, h, lb.slotQuants.slots[SLOT_GDN_B].ggml_type);
            }
            if (lb.gdnOutW) est_repack_bytes += prism_repack_required_bytes(h, value_dim, lb.slotQuants.slots[SLOT_GDN_OUT].ggml_type);
        }
        if (lb.moeHasDenseMlp != 0u) {
            uint32_t l_inter = lb.interDim;
            if (lb.gateUpFused && lb.gateUpW) {
                est_repack_bytes += prism_repack_required_bytes(2u * l_inter, h, lb.gateUpFusedQuant.ggml_type);
            } else {
                if (lb.gateW) est_repack_bytes += prism_repack_required_bytes(l_inter, h, lb.slotQuants.slots[SLOT_GATE].ggml_type);
                if (lb.upW) est_repack_bytes += prism_repack_required_bytes(l_inter, h, lb.slotQuants.slots[SLOT_UP].ggml_type);
            }
            if (lb.downW) est_repack_bytes += prism_repack_required_bytes(h, l_inter, lb.slotQuants.slots[SLOT_DOWN].ggml_type);
        }
    }
    int use_inplace = (max_ws > 0ull) && ((cur_alloc + est_repack_bytes) * 2ull > max_ws);
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        @autoreleasepool {
            PrismMetalLayerBuffers* lb = m.layers[l];
            int layer_repacked = 0;
            if (lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN) {
                uint32_t l_kv_heads = lb.numKvHeads;
                uint32_t l_head_dim = lb.headDim;
                uint32_t q_dim = c.num_q_heads * l_head_dim;
                uint32_t kv_dim = l_kv_heads * l_head_dim;
                uint32_t q_out = c.attn_output_gate ? (q_dim * 2u) : q_dim;
                int is_kv_shared = (lb.kvSourceLayer >= 0);
                if (!is_kv_shared && lb.qkvFused && lb.qkvW) {
                    lb.qkvW = prism_repack_try_slot_inplace(st, lb.qkvW, use_inplace && lb.qkvW != tied_embed, q_out + 2u * kv_dim, h, lb.qkvFusedQuant, budget_bytes, &layer_repacked);
                } else {
                    lb.qW = prism_repack_try_slot_inplace(st, lb.qW, use_inplace && lb.qW != tied_embed, q_out, h, lb.slotQuants.slots[SLOT_Q], budget_bytes, &layer_repacked);
                    if (!is_kv_shared) {
                        lb.kW = prism_repack_try_slot_inplace(st, lb.kW, use_inplace && lb.kW != tied_embed, kv_dim, h, lb.slotQuants.slots[SLOT_K], budget_bytes, &layer_repacked);
                        lb.vW = prism_repack_try_slot_inplace(st, lb.vW, use_inplace && lb.vW != tied_embed, kv_dim, h, lb.slotQuants.slots[SLOT_V], budget_bytes, &layer_repacked);
                    }
                }
                lb.oW = prism_repack_try_slot_inplace(st, lb.oW, use_inplace && lb.oW != tied_embed, h, q_dim, lb.slotQuants.slots[SLOT_O], budget_bytes, &layer_repacked);
            } else {
                uint32_t key_dim = c.gdn_num_k_heads * c.gdn_k_head_dim;
                uint32_t value_dim = c.gdn_num_v_heads * c.gdn_v_head_dim;
                uint32_t conv_dim = 2u * key_dim + value_dim;
                if (lb.gdnFused && lb.gdnInAllW) {
                    uint32_t all_dim = conv_dim + value_dim + 2u * c.gdn_num_v_heads;
                    lb.gdnInAllW = prism_repack_try_slot_inplace(st, lb.gdnInAllW, use_inplace && lb.gdnInAllW != tied_embed, all_dim, h, lb.gdnFusedQuant, budget_bytes, &layer_repacked);
                } else {
                    lb.gdnInQkvW = prism_repack_try_slot_inplace(st, lb.gdnInQkvW, use_inplace && lb.gdnInQkvW != tied_embed, conv_dim, h, lb.slotQuants.slots[SLOT_GDN_QKV], budget_bytes, &layer_repacked);
                    lb.gdnInZW = prism_repack_try_slot_inplace(st, lb.gdnInZW, use_inplace && lb.gdnInZW != tied_embed, value_dim, h, lb.slotQuants.slots[SLOT_GDN_Z], budget_bytes, &layer_repacked);
                    lb.gdnInAW = prism_repack_try_slot_inplace(st, lb.gdnInAW, use_inplace && lb.gdnInAW != tied_embed, c.gdn_num_v_heads, h, lb.slotQuants.slots[SLOT_GDN_A], budget_bytes, &layer_repacked);
                    lb.gdnInBW = prism_repack_try_slot_inplace(st, lb.gdnInBW, use_inplace && lb.gdnInBW != tied_embed, c.gdn_num_v_heads, h, lb.slotQuants.slots[SLOT_GDN_B], budget_bytes, &layer_repacked);
                }
                lb.gdnOutW = prism_repack_try_slot_inplace(st, lb.gdnOutW, use_inplace && lb.gdnOutW != tied_embed, h, value_dim, lb.slotQuants.slots[SLOT_GDN_OUT], budget_bytes, &layer_repacked);
            }
            if (lb.moeHasDenseMlp != 0u) {
                uint32_t l_inter = lb.interDim;
                if (lb.gateUpFused && lb.gateUpW) {
                    lb.gateUpW = prism_repack_try_slot_inplace(st, lb.gateUpW, use_inplace && lb.gateUpW != tied_embed, 2u * l_inter, h, lb.gateUpFusedQuant, budget_bytes, &layer_repacked);
                } else {
                    lb.gateW = prism_repack_try_slot_inplace(st, lb.gateW, use_inplace && lb.gateW != tied_embed, l_inter, h, lb.slotQuants.slots[SLOT_GATE], budget_bytes, &layer_repacked);
                    lb.upW = prism_repack_try_slot_inplace(st, lb.upW, use_inplace && lb.upW != tied_embed, l_inter, h, lb.slotQuants.slots[SLOT_UP], budget_bytes, &layer_repacked);
                }
                lb.downW = prism_repack_try_slot_inplace(st, lb.downW, use_inplace && lb.downW != tied_embed, h, l_inter, lb.slotQuants.slots[SLOT_DOWN], budget_bytes, &layer_repacked);
            }
            if (layer_repacked) repacked_layers++;
        }
    }
    if (m.lmHeadW) {
        @autoreleasepool {
            int lm_inplace = use_inplace && (m.lmHeadW != tied_embed);
            m.lmHeadW = prism_repack_try_slot_inplace(st, m.lmHeadW, lm_inplace, c.vocab_size, h, m.lmHeadQuant, budget_bytes, NULL);
        }
    }
    st.repackedLayerCount = repacked_layers;
    m.weightRepackActive = (st.repackedBytes > 0ull);
    fprintf(stderr,
        "[prism_hal_metal] weight_repack: active=%d layers=%u/%u inplace=%u repacked=%.1f MB freed=%.1f MB net=%.1f MB\n",
        m.weightRepackActive ? 1 : 0, repacked_layers, c.num_layers, st.inPlaceCount,
        (double)st.repackedBytes / (1024.0 * 1024.0),
        (double)st.freedBytes / (1024.0 * 1024.0),
        (double)st.netBytes / (1024.0 * 1024.0));
}

static inline id<MTLBuffer> prism_repack_lookup_locked(
    PrismMetalGraphModel* m,
    id<MTLBuffer> orig_buf,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t ggml_type
) {
    if (!m || !m.weightRepackActive || !m.repackState) return nil;
    return [(PrismMetalRepackState*)m.repackState lookupOrig:orig_buf outDim:out_dim inDim:in_dim ggmlType:ggml_type];
}

#endif /* PRISM_HAL_METAL_REPACK_H */
