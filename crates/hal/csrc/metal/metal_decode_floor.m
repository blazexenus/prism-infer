#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_common.h"
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

extern int prism_metal_graph_supports_metal4_tensor_ops(void);

typedef struct {
    uint64_t n_vec;
    uint32_t grid_threads;
    uint32_t _pad;
} PrismMetalStreamFloorParams;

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
} PrismMetalGemvBenchSpec;

typedef struct {
    double measured_gbps;
    double avg_us;
    uint64_t bytes_per_iter;
} PrismMetalGemvBenchResult;

static pthread_mutex_t g_floor_init_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_floor_init_attempted = 0;
static int g_floor_ready = 0;
static id<MTLDevice> g_floor_dev = nil;
static id<MTLCommandQueue> g_floor_queue = nil;
static id<MTLComputePipelineState> g_floor_pso = nil;

static NSString* const kPrismMetalDecodeFloorSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct StreamFloorParams {\n"
"    ulong n_vec;\n"
"    uint grid_threads;\n"
"    uint _pad;\n"
"};\n"
"kernel void prism_metal_decode_floor_stream_read(\n"
"    device const ulong4* src [[buffer(0)]],\n"
"    device ulong4* sink [[buffer(1)]],\n"
"    constant StreamFloorParams& p [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint sg [[simdgroup_index_in_threadgroup]],\n"
"    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {\n"
"    ulong4 acc0 = ulong4(0ul);\n"
"    ulong4 acc1 = ulong4(0ul);\n"
"    ulong stride = ulong(p.grid_threads);\n"
"    ulong i = ulong(gid);\n"
"    ulong n = p.n_vec;\n"
"    ulong unroll_end = (n > stride) ? (n - stride) : 0ul;\n"
"    for (; i < unroll_end; i += stride * 2ul) {\n"
"        acc0 ^= src[i];\n"
"        acc1 ^= src[i + stride];\n"
"    }\n"
"    for (; i < n; i += stride) {\n"
"        acc0 ^= src[i];\n"
"    }\n"
"    acc0 ^= acc1;\n"
"    ulong mixed = acc0.x ^ acc0.y ^ acc0.z ^ acc0.w;\n"
"    uint lo = uint(mixed & 0xFFFFFFFFul);\n"
"    uint hi = uint(mixed >> 32);\n"
"    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
"        lo ^= simd_shuffle_xor(lo, off);\n"
"        hi ^= simd_shuffle_xor(hi, off);\n"
"    }\n"
"    if (lane == 0u) {\n"
"        uint slot = tgid * sgs_per_tg + sg;\n"
"        sink[slot] = ulong4(ulong(lo) | (ulong(hi) << 32), 0ul, 0ul, 0ul);\n"
"    }\n"
"}\n";

static double monotonic_secs_now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int ensure_decode_floor_pipeline(void) {
    pthread_mutex_lock(&g_floor_init_mutex);
    if (g_floor_init_attempted) {
        int ok = g_floor_ready;
        pthread_mutex_unlock(&g_floor_init_mutex);
        return ok;
    }
    g_floor_init_attempted = 1;
    @autoreleasepool {
        g_floor_dev = MTLCreateSystemDefaultDevice();
        if (!g_floor_dev) {
            pthread_mutex_unlock(&g_floor_init_mutex);
            return 0;
        }
        g_floor_queue = [g_floor_dev newCommandQueue];
        if (!g_floor_queue) {
            pthread_mutex_unlock(&g_floor_init_mutex);
            return 0;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [g_floor_dev newLibraryWithSource:kPrismMetalDecodeFloorSource
                                                       options:nil
                                                         error:&err];
        if (!lib || err) {
            pthread_mutex_unlock(&g_floor_init_mutex);
            return 0;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"prism_metal_decode_floor_stream_read"];
        if (!fn) {
            pthread_mutex_unlock(&g_floor_init_mutex);
            return 0;
        }
        g_floor_pso = [g_floor_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_floor_pso || err) {
            pthread_mutex_unlock(&g_floor_init_mutex);
            return 0;
        }
        g_floor_ready = 1;
    }
    int ok = g_floor_ready;
    pthread_mutex_unlock(&g_floor_init_mutex);
    return ok;
}

static size_t align_down_size(size_t value, size_t alignment) {
    if (alignment == 0u) {
        return value;
    }
    return (value / alignment) * alignment;
}

static size_t align_up_size(size_t value, size_t alignment) {
    if (alignment == 0u) {
        return value;
    }
    size_t rem = value % alignment;
    return rem == 0u ? value : (value + (alignment - rem));
}

int prism_metal_measure_decode_floor_gbps(double* out_gbps) {
    if (!out_gbps) {
        return -1;
    }
    *out_gbps = 0.0;
    if (!ensure_decode_floor_pipeline()) {
        return -1;
    }

    @autoreleasepool {
        const size_t kMinBytes = 64ull * 1024ull * 1024ull;
        const size_t kTargetBytes = 256ull * 1024ull * 1024ull;
        const size_t kChunkCount = 4ull;
        const size_t kPage16K = 16384ull;
        const size_t kBufAlign = kChunkCount * kPage16K;

        size_t buf_bytes = kTargetBytes;
        uint64_t rec_max = (uint64_t)[g_floor_dev recommendedMaxWorkingSetSize];
        if (rec_max > 0ull) {
            size_t cap = (size_t)(rec_max / 16ull);
            if (buf_bytes > cap) {
                buf_bytes = cap;
            }
        }
        buf_bytes = align_down_size(buf_bytes, kBufAlign);
        if (buf_bytes < kMinBytes) {
            if (rec_max == 0ull || (rec_max / 16ull) >= kMinBytes) {
                buf_bytes = align_down_size(kMinBytes, kBufAlign);
            } else {
                return -1;
            }
        }

        const size_t chunk_bytes = buf_bytes / kChunkCount;
        const size_t vec_bytes = 32ull; /* sizeof(ulong4) */
        const uint64_t chunk_vecs = (uint64_t)(chunk_bytes / vec_bytes);
        if (chunk_vecs == 0ull) {
            return -1;
        }

        NSUInteger tew = [g_floor_pso threadExecutionWidth];
        if (tew == 0u) {
            tew = 32u;
        }
        NSUInteger max_tpg = [g_floor_pso maxTotalThreadsPerThreadgroup];
        NSUInteger threads_per_tg = 256u;
        if (threads_per_tg > max_tpg) {
            threads_per_tg = (max_tpg / tew) * tew;
            if (threads_per_tg == 0u) {
                threads_per_tg = tew;
            }
        }
        NSUInteger sgs_per_tg = (threads_per_tg + tew - 1u) / tew;
        if (sgs_per_tg == 0u) {
            sgs_per_tg = 1u;
        }

        uint32_t grid_tgs = 1024u;
        uint64_t max_useful_tgs = chunk_vecs / ((uint64_t)threads_per_tg * 4ull);
        if (max_useful_tgs < (uint64_t)grid_tgs && max_useful_tgs >= 64ull) {
            grid_tgs = (uint32_t)max_useful_tgs;
        }
        const uint32_t grid_threads = grid_tgs * (uint32_t)threads_per_tg;
        const size_t sink_bytes = (size_t)grid_tgs * (size_t)sgs_per_tg * vec_bytes;

        id<MTLBuffer> src_buf = [g_floor_dev newBufferWithLength:buf_bytes
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> sink_buf = [g_floor_dev newBufferWithLength:sink_bytes
                                                          options:MTLResourceStorageModeShared];
        if (!src_buf || !sink_buf) {
            return -1;
        }

        /* Dirty every 4 KiB page with distinct non-zero bytes to defeat zero-page CoW / compression. */
        uint8_t* raw_src = (uint8_t*)[src_buf contents];
        if (!raw_src) {
            return -1;
        }
        for (size_t off = 0u; off < buf_bytes; off += 4096u) {
            size_t page_idx = off >> 12;
            raw_src[off] = (uint8_t)(((page_idx * 37u) ^ 0x5Au) | 1u);
            if (off + 2048u < buf_bytes) {
                raw_src[off + 2048u] = (uint8_t)(((page_idx * 17u) ^ 0xA5u) | 1u);
            }
        }
        memset([sink_buf contents], 0, sink_bytes);

        PrismMetalStreamFloorParams params = { chunk_vecs, grid_threads, 0u };
        MTLSize grid_size = MTLSizeMake(grid_tgs, 1, 1);
        MTLSize tg_size = MTLSizeMake(threads_per_tg, 1, 1);

        /* 1 warmup pass sweeping all 4 segments so DRAM pages are resident and TLBs primed. */
        id<MTLCommandBuffer> warm_cmd = [g_floor_queue commandBuffer];
        if (!warm_cmd) {
            return -1;
        }
        id<MTLComputeCommandEncoder> warm_enc = [warm_cmd computeCommandEncoder];
        if (!warm_enc) {
            return -1;
        }
        [warm_enc setComputePipelineState:g_floor_pso];
        [warm_enc setBuffer:sink_buf offset:0 atIndex:1];
        [warm_enc setBytes:&params length:sizeof(params) atIndex:2];
        for (size_t c = 0u; c < kChunkCount; ++c) {
            [warm_enc setBuffer:src_buf offset:(NSUInteger)(c * chunk_bytes) atIndex:0];
            [warm_enc dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
        }
        [warm_enc endEncoding];
        [warm_cmd commit];
        [warm_cmd waitUntilCompleted];
        if ([warm_cmd status] != MTLCommandBufferStatusCompleted) {
            return -1;
        }

        /* 8 timed rotating passes across the 4 segments to evict Apple Silicon SLC / L2. */
        const size_t kNumPasses = 8ull;
        id<MTLCommandBuffer> cmd = [g_floor_queue commandBuffer];
        if (!cmd) {
            return -1;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            return -1;
        }
        [enc setComputePipelineState:g_floor_pso];
        [enc setBuffer:sink_buf offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        for (size_t pass = 0u; pass < kNumPasses; ++pass) {
            for (size_t step = 0u; step < kChunkCount; ++step) {
                size_t c = (step + pass) % kChunkCount;
                [enc setBuffer:src_buf offset:(NSUInteger)(c * chunk_bytes) atIndex:0];
                [enc dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
            }
        }
        [enc endEncoding];

        double t0 = monotonic_secs_now();
        [cmd commit];
        [cmd waitUntilCompleted];
        double t1 = monotonic_secs_now();
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return -1;
        }

        /* Observe sink value so the GPU output cannot be elided. */
        const volatile uint64_t* sink_words = (const volatile uint64_t*)[sink_buf contents];
        volatile uint64_t sink_observe = sink_words ? sink_words[0] : 0ull;
        (void)sink_observe;

        double elapsed_secs = 0.0;
        CFTimeInterval gpu_start = [cmd GPUStartTime];
        CFTimeInterval gpu_end = [cmd GPUEndTime];
        if (isfinite(gpu_start) && isfinite(gpu_end) && gpu_end > gpu_start &&
            (gpu_end - gpu_start) > 1e-6) {
            elapsed_secs = (double)(gpu_end - gpu_start);
        } else if (t1 > t0) {
            elapsed_secs = t1 - t0;
        }

        if (!isfinite(elapsed_secs) || elapsed_secs <= 0.0) {
            return -1;
        }
        double total_bytes = (double)kNumPasses * (double)buf_bytes;
        double gbps = (total_bytes / elapsed_secs) / 1e9;
        if (!isfinite(gbps) || gbps <= 0.0) {
            return -1;
        }
        *out_gbps = gbps;
        return 0;
    }
}

static id<MTLComputePipelineState> select_production_gemv_pso(
    uint32_t quant_mode,
    uint32_t ggml_type,
    uint32_t in_dim,
    int* out_needs_iq_buf
) {
    *out_needs_iq_buf = 0;
    switch (quant_mode) {
        case PRISM_METAL_QUANT_W8:
            return g_p_gemv_w8;
        case PRISM_METAL_QUANT_W4_HADAMARD_128:
            return g_p_gemv_w4;
        case PRISM_METAL_QUANT_FP8_E4M3:
        case PRISM_METAL_QUANT_FP8_UE8M0:
            return g_p_gemv_fp8;
        case PRISM_METAL_QUANT_NVFP4_E2M1:
            return g_p_gemv_nvfp4;
        case PRISM_METAL_QUANT_GGML:
            if (ggml_type == 12u && (in_dim & 255u) == 0u && g_p_gemv_q4_k != nil) {
                return g_p_gemv_q4_k;
            }
            if (ggml_type == 13u && (in_dim & 255u) == 0u && g_p_gemv_q5_k != nil) {
                return g_p_gemv_q5_k;
            }
            if (ggml_type == 14u && (in_dim & 255u) == 0u && g_p_gemv_q6_k != nil) {
                return g_p_gemv_q6_k;
            }
            if (ggml_type == 10u && (in_dim & 255u) == 0u && g_p_gemv_q2_k != nil) {
                return g_p_gemv_q2_k;
            }
            if (ggml_type == 11u && (in_dim & 255u) == 0u && g_p_gemv_q3_k != nil) {
                return g_p_gemv_q3_k;
            }
            if (ggml_type == 23u && (in_dim & 255u) == 0u && g_p_gemv_iq4_xs != nil) {
                return g_p_gemv_iq4_xs;
            }
            if (ggml_type == 8u && (in_dim & 31u) == 0u && g_p_gemv_q8_0 != nil) {
                return g_p_gemv_q8_0;
            }
            if (ggml_type == 2u && (in_dim & 31u) == 0u && g_p_gemv_q4_0 != nil) {
                return g_p_gemv_q4_0;
            }
            *out_needs_iq_buf = 1;
            return g_p_gemv_ggml;
        default:
            return nil;
    }
}

int prism_metal_bench_gemv_kernel(
    const PrismMetalGemvBenchSpec* spec,
    PrismMetalGemvBenchResult* out_result
) {
    if (!spec || !out_result || !spec->sample_weight_slot || !spec->x_vec) {
        return -1;
    }
    if (spec->rows == 0u || spec->cols == 0u || spec->slot_weight_bytes == 0u ||
        spec->num_slots == 0u || spec->measure_iters == 0u) {
        return -1;
    }
    if (spec->slot_scale_bytes > 0u && !spec->sample_scale_slot) {
        return -1;
    }
    memset(out_result, 0, sizeof(*out_result));

    /* Lazily initialize shared Metal graph device, queue, IQ tables, and production GEMV PSOs. */
    (void)prism_metal_graph_supports_metal4_tensor_ops();
    if (!g_init_ok || !g_dev || !g_queue) {
        return -1;
    }

    int needs_iq_buf = 0;
    id<MTLComputePipelineState> pso = select_production_gemv_pso(
        spec->quant_mode, spec->ggml_type, spec->cols, &needs_iq_buf);
    if (!pso) {
        return -2;
    }

    @autoreleasepool {
        const size_t w_stride = align_up_size((size_t)spec->slot_weight_bytes, 4096u);
        const size_t s_stride = spec->slot_scale_bytes > 0u
            ? align_up_size((size_t)spec->slot_scale_bytes, 4096u)
            : 0u;
        const size_t per_slot_total = w_stride + s_stride;
        if (per_slot_total == 0u) {
            return -1;
        }

        uint32_t num_slots = spec->num_slots;
        uint64_t rec_max = (uint64_t)[g_dev recommendedMaxWorkingSetSize];
        if (rec_max > 0ull) {
            size_t cap = (size_t)(rec_max / 16ull);
            size_t max_slots = cap / per_slot_total;
            if (max_slots < 2u) {
                max_slots = 2u;
            }
            if ((size_t)num_slots > max_slots) {
                num_slots = (uint32_t)max_slots;
            }
        }
        if (num_slots == 0u) {
            num_slots = 1u;
        }

        const size_t total_w_bytes = (size_t)num_slots * w_stride;
        const size_t total_s_bytes = s_stride > 0u ? ((size_t)num_slots * s_stride) : 64u;
        const size_t x_bytes = (size_t)spec->cols * sizeof(float);
        const size_t y_bytes = (size_t)spec->rows * sizeof(float);

        id<MTLBuffer> w_buf = [g_dev newBufferWithLength:total_w_bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> s_buf = [g_dev newBufferWithLength:total_s_bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> x_buf = [g_dev newBufferWithLength:x_bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_buf = [g_dev newBufferWithLength:y_bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dummy_buf = [g_dev newBufferWithLength:64u
                                                     options:MTLResourceStorageModeShared];
        if (!w_buf || !s_buf || !x_buf || !y_buf || !dummy_buf) {
            return -1;
        }

        uint8_t* w_dst = (uint8_t*)[w_buf contents];
        uint8_t* s_dst = (uint8_t*)[s_buf contents];
        for (uint32_t slot = 0u; slot < num_slots; ++slot) {
            memcpy(w_dst + (size_t)slot * w_stride, spec->sample_weight_slot, spec->slot_weight_bytes);
            if (s_stride > 0u) {
                memcpy(s_dst + (size_t)slot * s_stride, spec->sample_scale_slot, spec->slot_scale_bytes);
            }
        }
        if (s_stride == 0u) {
            memset(s_dst, 0, total_s_bytes);
        }
        memcpy([x_buf contents], spec->x_vec, x_bytes);
        memset([y_buf contents], 0, y_bytes);
        memset([dummy_buf contents], 0, 64u);

        uint32_t gs = spec->group_size > 0u ? spec->group_size : 128u;
        uint32_t groups_per_row = (spec->cols + gs - 1u) / gs;
        C_GemvQuantParams params = {
            spec->rows,
            spec->cols,
            gs,
            groups_per_row,
            0u,
            0u,
            1u,
            spec->quant_mode,
            spec->ggml_type
        };
        const uint32_t rows_per_tg = 8u;
        const uint32_t tg_threads =
            (pso == g_p_gemv_w8 || pso == g_p_gemv_w4 || pso == g_p_gemv_fp8 ||
             pso == g_p_gemv_nvfp4 || pso == g_p_gemv_q4_k) ? 128u : 64u;
        MTLSize grid = MTLSizeMake((spec->rows + rows_per_tg - 1u) / rows_per_tg, 1, 1);
        MTLSize tg = MTLSizeMake(tg_threads, 1, 1);
        id<MTLBuffer> iq_buf = g_iq_table_buf ? g_iq_table_buf : dummy_buf;

        if (spec->warmup_iters > 0u) {
            id<MTLCommandBuffer> wcmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> wenc = [wcmd computeCommandEncoder];
            if (!wcmd || !wenc) {
                return -1;
            }
            [wenc setComputePipelineState:pso];
            [wenc setBuffer:x_buf offset:0 atIndex:0];
            [wenc setBuffer:dummy_buf offset:0 atIndex:3];
            [wenc setBuffer:y_buf offset:0 atIndex:4];
            [wenc setBytes:&params length:sizeof(params) atIndex:5];
            if (needs_iq_buf) {
                [wenc setBuffer:iq_buf offset:0 atIndex:6];
            }
            for (uint32_t it = 0u; it < spec->warmup_iters; ++it) {
                uint32_t slot = it % num_slots;
                [wenc setBuffer:w_buf offset:(NSUInteger)((size_t)slot * w_stride) atIndex:1];
                [wenc setBuffer:s_buf offset:(NSUInteger)(s_stride > 0u ? (size_t)slot * s_stride : 0u) atIndex:2];
                [wenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [wenc endEncoding];
            [wcmd commit];
            [wcmd waitUntilCompleted];
            if ([wcmd status] != MTLCommandBufferStatusCompleted) {
                return -1;
            }
        }

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) {
            return -1;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:dummy_buf offset:0 atIndex:3];
        [enc setBuffer:y_buf offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        if (needs_iq_buf) {
            [enc setBuffer:iq_buf offset:0 atIndex:6];
        }
        for (uint32_t it = 0u; it < spec->measure_iters; ++it) {
            uint32_t slot = (spec->warmup_iters + it) % num_slots;
            [enc setBuffer:w_buf offset:(NSUInteger)((size_t)slot * w_stride) atIndex:1];
            [enc setBuffer:s_buf offset:(NSUInteger)(s_stride > 0u ? (size_t)slot * s_stride : 0u) atIndex:2];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];

        double t0 = monotonic_secs_now();
        [cmd commit];
        [cmd waitUntilCompleted];
        double t1 = monotonic_secs_now();
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return -1;
        }

        const float* y_out = (const float*)[y_buf contents];
        if (!y_out || !isfinite(y_out[0])) {
            return -3;
        }

        double elapsed_secs = 0.0;
        CFTimeInterval gpu_start = [cmd GPUStartTime];
        CFTimeInterval gpu_end = [cmd GPUEndTime];
        if (isfinite(gpu_start) && isfinite(gpu_end) && gpu_end > gpu_start &&
            (gpu_end - gpu_start) > 1e-6) {
            elapsed_secs = (double)(gpu_end - gpu_start);
        } else if (t1 > t0) {
            elapsed_secs = t1 - t0;
        }

        if (!isfinite(elapsed_secs) || elapsed_secs <= 0.0) {
            return -1;
        }

        uint64_t bytes_per_iter = (uint64_t)spec->slot_weight_bytes
            + (uint64_t)spec->slot_scale_bytes
            + (uint64_t)x_bytes
            + (uint64_t)y_bytes;
        double total_bytes = (double)bytes_per_iter * (double)spec->measure_iters;
        double gbps = (total_bytes / elapsed_secs) / 1e9;
        double avg_us = (elapsed_secs * 1e6) / (double)spec->measure_iters;
        if (!isfinite(gbps) || gbps <= 0.0 || !isfinite(avg_us) || avg_us <= 0.0) {
            return -1;
        }

        out_result->measured_gbps = gbps;
        out_result->avg_us = avg_us;
        out_result->bytes_per_iter = bytes_per_iter;
        return 0;
    }
}
