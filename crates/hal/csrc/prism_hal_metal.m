#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "prism_hal.h"
#include <math.h>
#include <pthread.h>
#include <string.h>

static id<MTLDevice> g_mtl_device = nil;
static id<MTLCommandQueue> g_mtl_queue = nil;
static id<MTLComputePipelineState> g_pso_gemm_nt = nil;
static id<MTLComputePipelineState> g_pso_gemm_nn = nil;
static id<MTLComputePipelineState> g_pso_gemv_f32 = nil;
static id<MTLComputePipelineState> g_pso_gemv_w8 = nil;
static id<MTLComputePipelineState> g_pso_gemv_w4 = nil;
static id<MTLComputePipelineState> g_pso_silu_mul = nil;
static id<MTLComputePipelineState> g_pso_wht_blk = nil;
static int g_mtl_init_attempted = 0;
static int g_mtl_ready = 0;
static pthread_mutex_t g_mtl_init_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Persistent shared-memory MTLBuffer registry for zero-copy UMA weight residency */
static NSMutableDictionary<NSNumber*, id<MTLBuffer>>* g_buf_table = nil;
static uint64_t g_next_buf_handle = 1;
static pthread_mutex_t g_buf_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Reusable scratch buffers for input x and output y to eliminate per-call allocations */
static id<MTLBuffer> g_scratch_x = nil;
static size_t g_scratch_x_cap = 0;
static id<MTLBuffer> g_scratch_y = nil;
static size_t g_scratch_y_cap = 0;
static id<MTLBuffer> g_scratch_gate = nil;
static id<MTLBuffer> g_scratch_up = nil;
static id<MTLBuffer> g_scratch_act = nil;
static size_t g_scratch_inter_cap = 0;
static pthread_mutex_t g_exec_mutex = PTHREAD_MUTEX_INITIALIZER;

typedef struct { uint32_t m; uint32_t n; uint32_t k; } MtlGemmParams;
typedef struct { uint32_t out_dim; uint32_t in_dim; } MtlGemvF32Params;
typedef struct { uint32_t out_dim; uint32_t in_dim; uint32_t group_size; uint32_t groups_per_row; } MtlGemvW8Params;

static NSString* const kPrismMetalSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct GemmParams { uint m; uint n; uint k; };\n"
"struct GemvF32Params { uint out_dim; uint in_dim; };\n"
"struct GemvW8Params { uint out_dim; uint in_dim; uint group_size; uint groups_per_row; };\n"
"kernel void prism_gemm_nt(\n"
"    device const float* A [[buffer(0)]],\n"
"    device const float* B [[buffer(1)]],\n"
"    device float* C [[buffer(2)]],\n"
"    constant GemmParams& p [[buffer(3)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.n || gid.y >= p.m) return;\n"
"    float acc = 0.0f;\n"
"    uint a_off = gid.y * p.k;\n"
"    uint b_off = gid.x * p.k;\n"
"    for (uint i = 0; i < p.k; ++i) {\n"
"        acc += A[a_off + i] * B[b_off + i];\n"
"    }\n"
"    C[gid.y * p.n + gid.x] = acc;\n"
"}\n"
"kernel void prism_gemm_nn(\n"
"    device const float* A [[buffer(0)]],\n"
"    device const float* B [[buffer(1)]],\n"
"    device float* C [[buffer(2)]],\n"
"    constant GemmParams& p [[buffer(3)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.n || gid.y >= p.m) return;\n"
"    float acc = 0.0f;\n"
"    uint a_off = gid.y * p.k;\n"
"    for (uint i = 0; i < p.k; ++i) {\n"
"        acc += A[a_off + i] * B[i * p.n + gid.x];\n"
"    }\n"
"    C[gid.y * p.n + gid.x] = acc;\n"
"}\n"
"/* 1 simdgroup (32 lanes) per output row with vectorized float4 loads + simd_sum */\n"
"kernel void prism_gemv_f32_simd(\n"
"    device const float* X [[buffer(0)]],\n"
"    device const float* W [[buffer(1)]],\n"
"    device float* Y [[buffer(2)]],\n"
"    constant GemvF32Params& p [[buffer(3)]],\n"
"    uint row [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"    if (row >= p.out_dim) return;\n"
"    device const float* w_row = W + row * p.in_dim;\n"
"    float acc = 0.0f;\n"
"    uint vec_end = p.in_dim & ~3u;\n"
"    for (uint j = lane * 4; j < vec_end; j += 128) {\n"
"        float4 xv = *reinterpret_cast<device const float4*>(X + j);\n"
"        float4 wv = *reinterpret_cast<device const float4*>(w_row + j);\n"
"        acc += dot(xv, wv);\n"
"    }\n"
"    for (uint j = vec_end + lane; j < p.in_dim; j += 32) {\n"
"        acc += X[j] * w_row[j];\n"
"    }\n"
"    float total = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        Y[row] = total;\n"
"    }\n"
"}\n"
"/* 1 simdgroup (32 lanes) per output row for W8A32 grouped quantization */\n"
"kernel void prism_gemv_w8a32_simd(\n"
"    device const float* X [[buffer(0)]],\n"
"    device const char* W [[buffer(1)]],\n"
"    device const float* S [[buffer(2)]],\n"
"    device float* Y [[buffer(3)]],\n"
"    constant GemvW8Params& p [[buffer(4)]],\n"
"    uint row [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"    if (row >= p.out_dim) return;\n"
"    device const char* w_row = W + row * p.in_dim;\n"
"    device const float* s_row = S + row * p.groups_per_row;\n"
"    float acc = 0.0f;\n"
"    for (uint g = 0; g < p.groups_per_row; ++g) {\n"
"        uint start = g * p.group_size;\n"
"        uint end = min(start + p.group_size, p.in_dim);\n"
"        float partial = 0.0f;\n"
"        for (uint j = start + lane; j < end; j += 32) {\n"
"            partial += float(w_row[j]) * X[j];\n"
"        }\n"
"        acc += partial * s_row[g];\n"
"    }\n"
"    float total = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        Y[row] = total;\n"
"    }\n"
"}\n"
"/* 1 simdgroup (32 lanes) per output row for W4A32 grouped quantization (2 nibbles/byte, bias +8) */\n"
"kernel void prism_gemv_w4a32_simd(\n"
"    device const float* X [[buffer(0)]],\n"
"    device const uchar* W [[buffer(1)]],\n"
"    device const float* S [[buffer(2)]],\n"
"    device float* Y [[buffer(3)]],\n"
"    constant GemvW8Params& p [[buffer(4)]],\n"
"    uint row [[threadgroup_position_in_grid]],\n"
"    uint lane [[thread_index_in_simdgroup]]) {\n"
"    if (row >= p.out_dim) return;\n"
"    uint packed_row_bytes = (p.in_dim + 1u) >> 1;\n"
"    device const uchar* w_row = W + row * packed_row_bytes;\n"
"    device const float* s_row = S + row * p.groups_per_row;\n"
"    float acc = 0.0f;\n"
"    for (uint g = 0; g < p.groups_per_row; ++g) {\n"
"        uint start = g * p.group_size;\n"
"        uint end = min(start + p.group_size, p.in_dim);\n"
"        float partial = 0.0f;\n"
"        for (uint j = start + lane * 2u; j < end; j += 64u) {\n"
"            uchar b = w_row[j >> 1];\n"
"            float w0 = float(int(b & 0x0Fu) - 8);\n"
"            partial += w0 * X[j];\n"
"            if (j + 1u < end) {\n"
"                float w1 = float(int(b >> 4) - 8);\n"
"                partial += w1 * X[j + 1u];\n"
"            }\n"
"        }\n"
"        acc += partial * s_row[g];\n"
"    }\n"
"    float total = simd_sum(acc);\n"
"    if (lane == 0) {\n"
"        Y[row] = total;\n"
"    }\n"
"}\n"
"kernel void prism_silu_mul(\n"
"    device const float* G [[buffer(0)]],\n"
"    device const float* U [[buffer(1)]],\n"
"    device float* O [[buffer(2)]],\n"
"    constant uint& n [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    if (gid >= n) return;\n"
"    float g = G[gid];\n"
"    O[gid] = (g / (1.0f + exp(-g))) * U[gid];\n"
"}\n"
"/* In-place Walsh-Hadamard transform on GPU (1 thread per block of block_size <= 64) */\n"
"kernel void prism_wht_blk(\n"
"    device float* D [[buffer(0)]],\n"
"    constant uint& n [[buffer(1)]],\n"
"    constant uint& block_size [[buffer(2)]],\n"
"    uint blk_id [[thread_position_in_grid]]) {\n"
"    uint offset = blk_id * block_size;\n"
"    if (offset + block_size > n) return;\n"
"    device float* blk = D + offset;\n"
"    for (uint h = 1; h < block_size; h <<= 1) {\n"
"        for (uint i = 0; i < block_size; i += (h << 1)) {\n"
"            for (uint j = i; j < i + h; ++j) {\n"
"                float u = blk[j];\n"
"                float v = blk[j + h];\n"
"                blk[j] = u + v;\n"
"                blk[j + h] = u - v;\n"
"            }\n"
"        }\n"
"    }\n"
"    float inv = rsqrt(float(block_size));\n"
"    for (uint i = 0; i < block_size; ++i) {\n"
"        blk[i] *= inv;\n"
"    }\n"
"}\n";

static int ensure_metal_ready(void) {
    pthread_mutex_lock(&g_mtl_init_mutex);
    if (g_mtl_init_attempted) {
        int ready = g_mtl_ready;
        pthread_mutex_unlock(&g_mtl_init_mutex);
        return ready;
    }
    g_mtl_init_attempted = 1;
    @autoreleasepool {
        g_mtl_device = MTLCreateSystemDefaultDevice();
        if (!g_mtl_device) {
            pthread_mutex_unlock(&g_mtl_init_mutex);
            return 0;
        }
        g_mtl_queue = [g_mtl_device newCommandQueue];
        if (!g_mtl_queue) {
            pthread_mutex_unlock(&g_mtl_init_mutex);
            return 0;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [g_mtl_device newLibraryWithSource:kPrismMetalSource options:nil error:&err];
        if (!lib || err) {
            pthread_mutex_unlock(&g_mtl_init_mutex);
            return 0;
        }
        id<MTLFunction> fn_nt = [lib newFunctionWithName:@"prism_gemm_nt"];
        id<MTLFunction> fn_nn = [lib newFunctionWithName:@"prism_gemm_nn"];
        id<MTLFunction> fn_vf = [lib newFunctionWithName:@"prism_gemv_f32_simd"];
        id<MTLFunction> fn_w8 = [lib newFunctionWithName:@"prism_gemv_w8a32_simd"];
        id<MTLFunction> fn_w4 = [lib newFunctionWithName:@"prism_gemv_w4a32_simd"];
        id<MTLFunction> fn_sm = [lib newFunctionWithName:@"prism_silu_mul"];
        id<MTLFunction> fn_wht = [lib newFunctionWithName:@"prism_wht_blk"];
        if (!fn_nt || !fn_nn || !fn_vf || !fn_w8 || !fn_w4 || !fn_sm || !fn_wht) {
            pthread_mutex_unlock(&g_mtl_init_mutex);
            return 0;
        }
        g_pso_gemm_nt = [g_mtl_device newComputePipelineStateWithFunction:fn_nt error:&err];
        if (!g_pso_gemm_nt || err) { pthread_mutex_unlock(&g_mtl_init_mutex); return 0; }
        g_pso_gemm_nn = [g_mtl_device newComputePipelineStateWithFunction:fn_nn error:&err];
        if (!g_pso_gemm_nn || err) { pthread_mutex_unlock(&g_mtl_init_mutex); return 0; }
        g_pso_gemv_f32 = [g_mtl_device newComputePipelineStateWithFunction:fn_vf error:&err];
        if (!g_pso_gemv_f32 || err) { pthread_mutex_unlock(&g_mtl_init_mutex); return 0; }
        g_pso_gemv_w8 = [g_mtl_device newComputePipelineStateWithFunction:fn_w8 error:&err];
        if (!g_pso_gemv_w8 || err) { pthread_mutex_unlock(&g_mtl_init_mutex); return 0; }
        g_pso_gemv_w4 = [g_mtl_device newComputePipelineStateWithFunction:fn_w4 error:&err];
        if (!g_pso_gemv_w4 || err) { pthread_mutex_unlock(&g_mtl_init_mutex); return 0; }
        g_pso_silu_mul = [g_mtl_device newComputePipelineStateWithFunction:fn_sm error:&err];
        if (!g_pso_silu_mul || err) { pthread_mutex_unlock(&g_mtl_init_mutex); return 0; }
        g_pso_wht_blk = [g_mtl_device newComputePipelineStateWithFunction:fn_wht error:&err];
        if (!g_pso_wht_blk || err) { pthread_mutex_unlock(&g_mtl_init_mutex); return 0; }
        g_buf_table = [[NSMutableDictionary alloc] init];
        g_mtl_ready = 1;
    }
    int ready = g_mtl_ready;
    pthread_mutex_unlock(&g_mtl_init_mutex);
    return ready;
}

uint64_t prism_hal_metal_register_nocopy(const void* page_aligned_ptr, size_t aligned_bytes) {
    if (!ensure_metal_ready() || !page_aligned_ptr || aligned_bytes == 0) {
        return 0;
    }
    if ((((uintptr_t)page_aligned_ptr) & 16383u) != 0u || (aligned_bytes & 16383u) != 0u) {
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = [g_mtl_device newBufferWithBytesNoCopy:(void*)page_aligned_ptr
                                                            length:aligned_bytes
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
        if (!buf) {
            return 0;
        }
        pthread_mutex_lock(&g_buf_mutex);
        uint64_t handle = g_next_buf_handle++;
        g_buf_table[@(handle)] = buf;
        pthread_mutex_unlock(&g_buf_mutex);
        return handle;
    }
}

static uint64_t metal_register_buffer(const void* data, size_t bytes) {
    if (!ensure_metal_ready() || !data || bytes == 0) {
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = [g_mtl_device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            return 0;
        }
        pthread_mutex_lock(&g_buf_mutex);
        uint64_t handle = g_next_buf_handle++;
        g_buf_table[@(handle)] = buf;
        pthread_mutex_unlock(&g_buf_mutex);
        return handle;
    }
}

static void metal_unregister_buffer(uint64_t handle) {
    if (handle == 0 || !g_buf_table) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_lock(&g_buf_mutex);
        [g_buf_table removeObjectForKey:@(handle)];
        pthread_mutex_unlock(&g_buf_mutex);
    }
}

static id<MTLBuffer> lookup_buffer(uint64_t handle) {
    if (handle == 0 || !g_buf_table) {
        return nil;
    }
    pthread_mutex_lock(&g_buf_mutex);
    id<MTLBuffer> buf = g_buf_table[@(handle)];
    pthread_mutex_unlock(&g_buf_mutex);
    return buf;
}

static int ensure_scratch_buffers(size_t x_bytes, size_t y_bytes) {
    if (x_bytes > g_scratch_x_cap) {
        size_t next = x_bytes < 65536 ? 65536 : x_bytes * 2;
        g_scratch_x = [g_mtl_device newBufferWithLength:next options:MTLResourceStorageModeShared];
        if (!g_scratch_x) return 0;
        g_scratch_x_cap = next;
    }
    if (y_bytes > g_scratch_y_cap) {
        size_t next = y_bytes < 65536 ? 65536 : y_bytes * 2;
        g_scratch_y = [g_mtl_device newBufferWithLength:next options:MTLResourceStorageModeShared];
        if (!g_scratch_y) return 0;
        g_scratch_y_cap = next;
    }
    return 1;
}

static int ensure_inter_buffers(size_t inter_bytes) {
    if (inter_bytes > g_scratch_inter_cap) {
        size_t next = inter_bytes < 65536 ? 65536 : inter_bytes * 2;
        g_scratch_gate = [g_mtl_device newBufferWithLength:next options:MTLResourceStorageModeShared];
        g_scratch_up = [g_mtl_device newBufferWithLength:next options:MTLResourceStorageModeShared];
        g_scratch_act = [g_mtl_device newBufferWithLength:next options:MTLResourceStorageModeShared];
        if (!g_scratch_gate || !g_scratch_up || !g_scratch_act) return 0;
        g_scratch_inter_cap = next;
    }
    return 1;
}

static int metal_swiglu_w8a32_fused(
    size_t hidden_dim,
    size_t inter_dim,
    size_t group_size,
    size_t wht_block_size,
    const float* x_rot,
    uint64_t gate_w,
    uint64_t gate_s,
    uint64_t up_w,
    uint64_t up_s,
    uint64_t down_w,
    uint64_t down_s,
    float* out
) {
    if (!ensure_metal_ready() || !x_rot || !out || hidden_dim == 0 || inter_dim == 0 || group_size == 0) {
        return -1;
    }
    id<MTLBuffer> b_gw = lookup_buffer(gate_w);
    id<MTLBuffer> b_gs = lookup_buffer(gate_s);
    id<MTLBuffer> b_uw = lookup_buffer(up_w);
    id<MTLBuffer> b_us = lookup_buffer(up_s);
    id<MTLBuffer> b_dw = lookup_buffer(down_w);
    id<MTLBuffer> b_ds = lookup_buffer(down_s);
    size_t req_up_w = inter_dim * hidden_dim;
    size_t req_up_s = inter_dim * ((hidden_dim + group_size - 1u) / group_size) * sizeof(float);
    size_t req_dn_s = hidden_dim * ((inter_dim + group_size - 1u) / group_size) * sizeof(float);
    if (!b_gw || !b_gs || !b_uw || !b_us || !b_dw || !b_ds ||
        [b_gw length] < req_up_w || [b_gs length] < req_up_s ||
        [b_uw length] < req_up_w || [b_us length] < req_up_s ||
        [b_dw length] < req_up_w || [b_ds length] < req_dn_s) {
        return -1;
    }
    @autoreleasepool {
        pthread_mutex_lock(&g_exec_mutex);
        size_t h_bytes = hidden_dim * sizeof(float);
        size_t i_bytes = inter_dim * sizeof(float);
        if (!ensure_scratch_buffers(h_bytes, h_bytes) || !ensure_inter_buffers(i_bytes)) {
            pthread_mutex_unlock(&g_exec_mutex);
            return -1;
        }
        memcpy([g_scratch_x contents], x_rot, h_bytes);

        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        MtlGemvW8Params p_up = {
            (uint32_t)inter_dim,
            (uint32_t)hidden_dim,
            (uint32_t)group_size,
            (uint32_t)((hidden_dim + group_size - 1) / group_size)
        };
        /* 1. gate = W_gate * x_rot */
        [enc setComputePipelineState:g_pso_gemv_w8];
        [enc setBuffer:g_scratch_x offset:0 atIndex:0];
        [enc setBuffer:b_gw offset:0 atIndex:1];
        [enc setBuffer:b_gs offset:0 atIndex:2];
        [enc setBuffer:g_scratch_gate offset:0 atIndex:3];
        [enc setBytes:&p_up length:sizeof(p_up) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(inter_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        /* 2. up = W_up * x_rot */
        [enc setBuffer:b_uw offset:0 atIndex:1];
        [enc setBuffer:b_us offset:0 atIndex:2];
        [enc setBuffer:g_scratch_up offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(inter_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        /* 3. act = silu(gate) * up */
        uint32_t n_inter = (uint32_t)inter_dim;
        [enc setComputePipelineState:g_pso_silu_mul];
        [enc setBuffer:g_scratch_gate offset:0 atIndex:0];
        [enc setBuffer:g_scratch_up offset:0 atIndex:1];
        [enc setBuffer:g_scratch_act offset:0 atIndex:2];
        [enc setBytes:&n_inter length:sizeof(n_inter) atIndex:3];
        NSUInteger tg_sm = inter_dim < 256 ? inter_dim : 256;
        [enc dispatchThreads:MTLSizeMake(inter_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sm, 1, 1)];

        /* 4. Optional WHT rotation on act before W_down */
        if (wht_block_size > 1 && (inter_dim % wht_block_size) == 0) {
            uint32_t blk_sz = (uint32_t)wht_block_size;
            uint32_t num_blks = (uint32_t)(inter_dim / wht_block_size);
            [enc setComputePipelineState:g_pso_wht_blk];
            [enc setBuffer:g_scratch_act offset:0 atIndex:0];
            [enc setBytes:&n_inter length:sizeof(n_inter) atIndex:1];
            [enc setBytes:&blk_sz length:sizeof(blk_sz) atIndex:2];
            NSUInteger tg_w = num_blks < 64 ? num_blks : 64;
            [enc dispatchThreads:MTLSizeMake(num_blks, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
        }

        /* 5. out = W_down * act */
        MtlGemvW8Params p_down = {
            (uint32_t)hidden_dim,
            (uint32_t)inter_dim,
            (uint32_t)group_size,
            (uint32_t)((inter_dim + group_size - 1) / group_size)
        };
        [enc setComputePipelineState:g_pso_gemv_w8];
        [enc setBuffer:g_scratch_act offset:0 atIndex:0];
        [enc setBuffer:b_dw offset:0 atIndex:1];
        [enc setBuffer:b_ds offset:0 atIndex:2];
        [enc setBuffer:g_scratch_y offset:0 atIndex:3];
        [enc setBytes:&p_down length:sizeof(p_down) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(hidden_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            memcpy(out, [g_scratch_y contents], h_bytes);
        }
        pthread_mutex_unlock(&g_exec_mutex);
        return ok ? 0 : -1;
    }
}

static uint64_t metal_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static void metal_hash_feed(uint64_t* h0, uint64_t* h1, const void* data, size_t len) {
    const uint64_t p0 = 0x00000100000001B3ull;
    const uint64_t p1 = 0x9E3779B185EBCA87ull;
    const uint8_t* bytes = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        *h0 = (*h0 ^ (uint64_t)bytes[i]) * p0;
        uint64_t x = *h1 ^ (uint64_t)bytes[i];
        *h1 = ((x << 7) | (x >> 57)) * p1;
    }
    *h0 = (*h0 ^ 0xFFull) * p0;
    *h1 = (*h1 ^ 0xA5ull) * p1;
}

static void metal_derive_device_uuid(
    uint64_t registry_id,
    const char* device_name,
    uint64_t total_mem,
    uint8_t out_uuid[16]
) {
    static const char kDomainTag[] = "prism-infer-mtl-v1";
    uint64_t h0 = 0xCBF29CE484222325ull;
    uint64_t h1 = 0xAF63BD4C8601B7DFull;
    metal_hash_feed(&h0, &h1, kDomainTag, sizeof(kDomainTag) - 1u);
    metal_hash_feed(&h0, &h1, &registry_id, sizeof(registry_id));
    metal_hash_feed(&h0, &h1, device_name, strlen(device_name));
    metal_hash_feed(&h0, &h1, &total_mem, sizeof(total_mem));
    uint64_t w0 = metal_splitmix64(h0);
    uint64_t w1 = metal_splitmix64(h1);
    for (int i = 0; i < 8; ++i) {
        out_uuid[i] = (uint8_t)((w0 >> ((7 - i) * 8)) & 0xFFu);
        out_uuid[8 + i] = (uint8_t)((w1 >> ((7 - i) * 8)) & 0xFFu);
    }
    out_uuid[6] = (uint8_t)((out_uuid[6] & 0x0Fu) | 0x50u);
    out_uuid[8] = (uint8_t)((out_uuid[8] & 0x3Fu) | 0x80u);
}

static int metal_probe_device(PrismHalDeviceInfo* out_info) {
    if (!out_info || !ensure_metal_ready()) {
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = PRISM_HAL_ABI_VERSION;
    out_info->backend_kind = PRISM_HAL_BACKEND_METAL;
    out_info->weight_layout_ver = 2u;
    out_info->supports_w4_kernel = 1u;
    @autoreleasepool {
        uint64_t max_ws = (uint64_t)[g_mtl_device recommendedMaxWorkingSetSize];
        out_info->total_memory_bytes = max_ws;
        out_info->available_memory_bytes = max_ws;
        /* macOS UMA safe wired memory budget: recommendedMaxWorkingSetSize * 0.90 */
        out_info->safe_mem_budget_bytes = (max_ws * 9u) / 10u;
        out_info->is_unified_memory = [g_mtl_device hasUnifiedMemory] ? 1u : 0u;
        out_info->est_bandwidth_gbps = 307.0;
        /* Runtime Metal 4 TensorOps probe without compile-time SDK lock-in (M1-M4 safely returns 0) */
        SEL m4_sel = NSSelectorFromString(@"newMTL4CommandQueue");
        out_info->supports_metal4_tensor_ops = [g_mtl_device respondsToSelector:m4_sel] ? 1u : 0u;
        const char* cname = [[g_mtl_device name] UTF8String];
        if (cname) {
            snprintf(out_info->device_name, sizeof(out_info->device_name), "%s (Metal UMA)", cname);
            if (strstr(cname, "M5") != NULL) {
                snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "apple_m5");
            } else if (strstr(cname, "M4") != NULL) {
                snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "apple_m4");
            } else {
                snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "apple_metal");
            }
        } else {
            snprintf(out_info->device_name, sizeof(out_info->device_name), "Apple Metal GPU");
            snprintf(out_info->arch_tag, sizeof(out_info->arch_tag), "apple_metal");
        }
        out_info->memory_domain_kind = out_info->is_unified_memory
            ? PRISM_HAL_MEMORY_DOMAIN_UNIFIED_UMA
            : PRISM_HAL_MEMORY_DOMAIN_DEDICATED_VRAM;
        out_info->numa_node_id = 0u;
        metal_derive_device_uuid(
            (uint64_t)[g_mtl_device registryID],
            out_info->device_name,
            out_info->total_memory_bytes,
            out_info->device_uuid
        );
    }
    return 0;
}

static int metal_gemv_w4a32_resident(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    uint64_t w_q4_handle,
    uint64_t scales_handle,
    float* y
) {
    if (!ensure_metal_ready() || !x || !y || out_dim == 0 || in_dim == 0 || group_size == 0) {
        return -1;
    }
    id<MTLBuffer> buf_w = lookup_buffer(w_q4_handle);
    id<MTLBuffer> buf_s = lookup_buffer(scales_handle);
    size_t req_w = out_dim * ((in_dim + 1u) / 2u);
    size_t req_s = out_dim * ((in_dim + group_size - 1u) / group_size) * sizeof(float);
    if (!buf_w || !buf_s || [buf_w length] < req_w || [buf_s length] < req_s) {
        return -1;
    }
    @autoreleasepool {
        pthread_mutex_lock(&g_exec_mutex);
        size_t x_bytes = in_dim * sizeof(float);
        size_t y_bytes = out_dim * sizeof(float);
        if (!ensure_scratch_buffers(x_bytes, y_bytes)) {
            pthread_mutex_unlock(&g_exec_mutex);
            return -1;
        }
        memcpy([g_scratch_x contents], x, x_bytes);
        size_t groups_per_row = (in_dim + group_size - 1) / group_size;
        MtlGemvW8Params params = {
            (uint32_t)out_dim,
            (uint32_t)in_dim,
            (uint32_t)group_size,
            (uint32_t)groups_per_row
        };
        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_pso_gemv_w4];
        [enc setBuffer:g_scratch_x offset:0 atIndex:0];
        [enc setBuffer:buf_w offset:0 atIndex:1];
        [enc setBuffer:buf_s offset:0 atIndex:2];
        [enc setBuffer:g_scratch_y offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            memcpy(y, [g_scratch_y contents], y_bytes);
        }
        pthread_mutex_unlock(&g_exec_mutex);
        return ok ? 0 : -1;
    }
}

static int g_mtl_prof_cached = 0;
static int32_t g_mtl_m_cross = 32;
static double g_mtl_prefill_us = 18.0;

static int metal_profile_gemm_crossover(int32_t* out_m_cross, double* out_prefill_us_per_tok) {
    if (!g_mtl_prof_cached && ensure_metal_ready()) {
        int32_t cpu_mc = 16;
        double cpu_us = 18.0;
        const PrismHalVTable* cpu = prism_hal_cpu_vtable();
        if (cpu && cpu->profile_gemm_crossover) {
            (void)cpu->profile_gemm_crossover(&cpu_mc, &cpu_us);
        }
        g_mtl_m_cross = (cpu_mc >= 16 && cpu_mc <= 64) ? (cpu_mc < 32 ? 32 : cpu_mc) : 32;
        g_mtl_prefill_us = (cpu_us > 1.0) ? cpu_us : 18.0;
        g_mtl_prof_cached = 1;
    }
    if (out_m_cross) {
        *out_m_cross = g_mtl_m_cross;
    }
    if (out_prefill_us_per_tok) {
        *out_prefill_us_per_tok = g_mtl_prefill_us;
    }
    return 0;
}

static int metal_query_device_health(int32_t dev_id, HalDeviceHealth* out_health) {
    if (!out_health || dev_id < 0 || !ensure_metal_ready()) {
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> target_dev = nil;
        if (dev_id == 0) {
            target_dev = g_mtl_device;
        } else {
            NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
            if ((NSUInteger)dev_id < [devices count]) {
                target_dev = devices[(NSUInteger)dev_id];
            }
        }
        if (!target_dev) {
            return -1;
        }
        const PrismHalVTable* cpu = prism_hal_cpu_vtable();
        if (!cpu || !cpu->query_device_health || cpu->query_device_health(0, out_health) != 0) {
            memset(out_health, 0, sizeof(*out_health));
        }
        uint64_t total_vram = (uint64_t)[target_dev recommendedMaxWorkingSetSize];
        uint64_t mtl_alloc = (uint64_t)[target_dev currentAllocatedSize];
        uint64_t used_vram = (mtl_alloc > out_health->vram_used_bytes)
            ? mtl_alloc
            : out_health->vram_used_bytes;
        if (total_vram > 0 && used_vram > total_vram) {
            used_vram = total_vram;
        }
        out_health->vram_total_bytes = total_vram;
        out_health->vram_used_bytes = used_vram;
        NSProcessInfoThermalState thermal = [[NSProcessInfo processInfo] thermalState];
        if (thermal == NSProcessInfoThermalStateSerious ||
            thermal == NSProcessInfoThermalStateCritical) {
            out_health->throttled = 1u;
        }
        out_health->ecc_uncorrected_errors = 0u;
        out_health->healthy = 1u;
    }
    return 0;
}

static int metal_verify_tree_mask_support(HalVerifyMaskMode mode) {
    switch (mode) {
        case HAL_VERIFY_MASK_NONE:
        case HAL_VERIFY_MASK_CAUSAL:
        case HAL_VERIFY_MASK_TREE:
            return 1;
        default:
            return 0;
    }
}

static int metal_gemv_f32_resident(
    size_t out_dim,
    size_t in_dim,
    const float* x,
    uint64_t weight_handle,
    float* y
) {
    if (!ensure_metal_ready() || !x || !y || out_dim == 0 || in_dim == 0) {
        return -1;
    }
    id<MTLBuffer> buf_w = lookup_buffer(weight_handle);
    if (!buf_w || [buf_w length] < out_dim * in_dim * sizeof(float)) {
        return -1;
    }
    @autoreleasepool {
        pthread_mutex_lock(&g_exec_mutex);
        size_t x_bytes = in_dim * sizeof(float);
        size_t y_bytes = out_dim * sizeof(float);
        if (!ensure_scratch_buffers(x_bytes, y_bytes)) {
            pthread_mutex_unlock(&g_exec_mutex);
            return -1;
        }
        memcpy([g_scratch_x contents], x, x_bytes);
        MtlGemvF32Params params = { (uint32_t)out_dim, (uint32_t)in_dim };
        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_pso_gemv_f32];
        [enc setBuffer:g_scratch_x offset:0 atIndex:0];
        [enc setBuffer:buf_w offset:0 atIndex:1];
        [enc setBuffer:g_scratch_y offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            memcpy(y, [g_scratch_y contents], y_bytes);
        }
        pthread_mutex_unlock(&g_exec_mutex);
        return ok ? 0 : -1;
    }
}

static int metal_gemv_w8a32_resident(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    uint64_t w_handle,
    uint64_t scales_handle,
    float* y
) {
    if (!ensure_metal_ready() || !x || !y || out_dim == 0 || in_dim == 0 || group_size == 0) {
        return -1;
    }
    id<MTLBuffer> buf_w = lookup_buffer(w_handle);
    id<MTLBuffer> buf_s = lookup_buffer(scales_handle);
    size_t req_w8 = out_dim * in_dim;
    size_t req_s8 = out_dim * ((in_dim + group_size - 1u) / group_size) * sizeof(float);
    if (!buf_w || !buf_s || [buf_w length] < req_w8 || [buf_s length] < req_s8) {
        return -1;
    }
    @autoreleasepool {
        pthread_mutex_lock(&g_exec_mutex);
        size_t x_bytes = in_dim * sizeof(float);
        size_t y_bytes = out_dim * sizeof(float);
        if (!ensure_scratch_buffers(x_bytes, y_bytes)) {
            pthread_mutex_unlock(&g_exec_mutex);
            return -1;
        }
        memcpy([g_scratch_x contents], x, x_bytes);
        size_t groups_per_row = (in_dim + group_size - 1) / group_size;
        MtlGemvW8Params params = {
            (uint32_t)out_dim,
            (uint32_t)in_dim,
            (uint32_t)group_size,
            (uint32_t)groups_per_row
        };
        id<MTLCommandBuffer> cmd = [g_mtl_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_pso_gemv_w8];
        [enc setBuffer:g_scratch_x offset:0 atIndex:0];
        [enc setBuffer:buf_w offset:0 atIndex:1];
        [enc setBuffer:buf_s offset:0 atIndex:2];
        [enc setBuffer:g_scratch_y offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        int ok = ([cmd status] == MTLCommandBufferStatusCompleted);
        if (ok) {
            memcpy(y, [g_scratch_y contents], y_bytes);
        }
        pthread_mutex_unlock(&g_exec_mutex);
        return ok ? 0 : -1;
    }
}

static int metal_gemm_f32(
    size_t m,
    size_t n,
    size_t k,
    const float* a,
    const float* b,
    float* c,
    int trans_b
) {
    /* Non-resident host pointers: Accelerate BLAS avoids per-call GPU buffer copy overhead */
    return prism_hal_cpu_vtable()->gemm_f32(m, n, k, a, b, c, trans_b);
}

static int metal_gemv_w8a32(
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    const float* x,
    const int8_t* w_q8,
    const float* scales,
    float* y
) {
    /* Non-resident host pointers: NEON CPU avoids per-call GPU buffer copy overhead */
    return prism_hal_cpu_vtable()->gemv_w8a32(out_dim, in_dim, group_size, x, w_q8, scales, y);
}

static PrismHalVTable g_metal_vtable;
static int g_metal_vtable_ready = 0;

static int metal_comm_init_rank(
    uint64_t* out_comm_handle,
    int32_t nranks,
    const uint8_t uid_16b[16],
    int32_t rank,
    int32_t dev_id
) {
    if (nranks != 1) {
        return PRISM_HAL_ERR_UNSUPPORTED;
    }
    return prism_hal_comm_init_rank(out_comm_handle, nranks, uid_16b, rank, dev_id);
}

static int metal_exec_plan_compile(const PrismExecPlanDesc* desc, uint64_t* out_plan_handle) {
    return prism_exec_plan_compile_with_vtable(&g_metal_vtable, desc, out_plan_handle);
}

const PrismHalVTable* prism_hal_metal_vtable(void) {
    if (!ensure_metal_ready()) {
        return NULL;
    }
    pthread_mutex_lock(&g_mtl_init_mutex);
    if (!g_metal_vtable_ready) {
        const PrismHalVTable* cpu = prism_hal_cpu_vtable();
        g_metal_vtable = *cpu;
        g_metal_vtable.abi_version = PRISM_HAL_ABI_VERSION;
        g_metal_vtable.backend_kind = PRISM_HAL_BACKEND_METAL;
        g_metal_vtable.probe_device = metal_probe_device;
        g_metal_vtable.gemm_f32 = metal_gemm_f32;
        g_metal_vtable.gemv_w8a32 = metal_gemv_w8a32;
        g_metal_vtable.register_buffer = metal_register_buffer;
        g_metal_vtable.unregister_buffer = metal_unregister_buffer;
        g_metal_vtable.gemv_f32_resident = metal_gemv_f32_resident;
        g_metal_vtable.gemv_w8a32_resident = metal_gemv_w8a32_resident;
        g_metal_vtable.swiglu_w8a32_fused = metal_swiglu_w8a32_fused;
        g_metal_vtable.gemv_w4a32_resident = metal_gemv_w4a32_resident;
        g_metal_vtable.profile_gemm_crossover = metal_profile_gemm_crossover;
        g_metal_vtable.query_device_health = metal_query_device_health;
        g_metal_vtable.verify_tree_mask_support = metal_verify_tree_mask_support;
        g_metal_vtable.comm_generate_uid = prism_hal_comm_generate_uid;
        g_metal_vtable.comm_init_rank = metal_comm_init_rank;
        g_metal_vtable.comm_destroy = prism_hal_comm_destroy;
        g_metal_vtable.all_reduce_sum_f32 = prism_hal_comm_all_reduce_sum_f32;
        g_metal_vtable.all_gather_f32 = prism_hal_comm_all_gather_f32;
        g_metal_vtable.exec_plan_compile = metal_exec_plan_compile;
        g_metal_vtable.exec_plan_run = prism_exec_plan_run_common;
        g_metal_vtable.exec_plan_destroy = prism_exec_plan_destroy_common;
        g_metal_vtable_ready = 1;
    }
    pthread_mutex_unlock(&g_mtl_init_mutex);
    return &g_metal_vtable;
}
