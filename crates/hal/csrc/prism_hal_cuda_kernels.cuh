/*
 * CUDA kernels and CUDA Graph capture/replay state machine for prism_hal_cuda_plugin.cu.
 * Included directly by prism_hal_cuda_plugin.cu after type/state declarations.
 */
#ifndef PRISM_HAL_CUDA_KERNELS_CUH
#define PRISM_HAL_CUDA_KERNELS_CUH

#define PRISM_GEMM_F32_TILE 32u

__global__ static void k_gemm_f32(
    size_t m, size_t n, size_t k,
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
    int trans_b
) {
    __shared__ float s_a[PRISM_GEMM_F32_TILE][PRISM_GEMM_F32_TILE + 1u];
    __shared__ float s_b[PRISM_GEMM_F32_TILE][PRISM_GEMM_F32_TILE + 1u];

    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
    const size_t col = (size_t)blockIdx.x * PRISM_GEMM_F32_TILE + tx;
    const size_t row = (size_t)blockIdx.y * PRISM_GEMM_F32_TILE + ty;

    float acc = 0.0f;
    for (size_t k0 = 0; k0 < k; k0 += PRISM_GEMM_F32_TILE) {
        const size_t a_col = k0 + tx;
        s_a[ty][tx] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;

        if (trans_b) {
            const size_t b_row = (size_t)blockIdx.x * PRISM_GEMM_F32_TILE + ty;
            const size_t b_col = k0 + tx;
            s_b[tx][ty] = (b_row < n && b_col < k) ? b[b_row * k + b_col] : 0.0f;
        } else {
            const size_t b_row = k0 + ty;
            s_b[ty][tx] = (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned p = 0u; p < PRISM_GEMM_F32_TILE; ++p) {
            acc = fmaf(s_a[ty][p], s_b[p][tx], acc);
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

__global__ static void k_gemv_f32_warp(
    size_t out_dim, size_t in_dim,
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y
) {
    size_t row = blockIdx.x;
    unsigned lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const float* w_row = w + row * in_dim;
    float acc = 0.0f;
    for (size_t j = lane; j < in_dim; j += 32) acc += w_row[j] * x[j];
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ static void k_gemv_w8a32_warp(
    size_t out_dim, size_t in_dim, size_t group_size, size_t groups_per_row,
    const float* __restrict__ x, const int8_t* __restrict__ w,
    const float* __restrict__ scales, float* __restrict__ y
) {
    size_t row = blockIdx.x;
    unsigned lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const int8_t* w_row = w + row * in_dim;
    const float* s_row = scales + row * groups_per_row;
    float acc = 0.0f;
    for (size_t g = 0; g < groups_per_row; ++g) {
        size_t start = g * group_size;
        size_t end = start + group_size;
        if (end > in_dim) end = in_dim;
        float partial = 0.0f;
        for (size_t j = start + lane; j < end; j += 32) partial += (float)w_row[j] * x[j];
        acc += partial * s_row[g];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ static void k_gemv_w4a32_warp(
    size_t out_dim, size_t in_dim, size_t group_size, size_t groups_per_row,
    const float* __restrict__ x, const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales, float* __restrict__ y
) {
    size_t row = blockIdx.x;
    unsigned lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    size_t packed_row_bytes = (in_dim + 1u) >> 1;
    const uint8_t* w_row = w_packed + row * packed_row_bytes;
    const float* s_row = scales + row * groups_per_row;
    float acc = 0.0f;
    for (size_t g = 0; g < groups_per_row; ++g) {
        size_t start = g * group_size;
        size_t end = start + group_size;
        if (end > in_dim) end = in_dim;
        float partial = 0.0f;
        for (size_t j = start + (size_t)lane * 2u; j < end; j += 64u) {
            uint8_t byte = w_row[j >> 1];
            float w0 = (float)((int)(byte & 0x0Fu) - 8);
            partial += w0 * x[j];
            if (j + 1u < end) {
                float w1 = (float)((int)(byte >> 4) - 8);
                partial += w1 * x[j + 1u];
            }
        }
        acc += partial * s_row[g];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ static void k_gemv_fp8_e4m3_warp(
    size_t out_dim, size_t in_dim, size_t group_size, size_t groups_per_row,
    const float* __restrict__ x, const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ scales, float* __restrict__ y
) {
    size_t row = blockIdx.x;
    unsigned lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const uint8_t* w_row = w_fp8 + row * in_dim;
    const float* s_row = scales + row * groups_per_row;
    float acc = 0.0f;
    for (size_t g = 0; g < groups_per_row; ++g) {
        size_t start = g * group_size;
        size_t end = start + group_size;
        if (end > in_dim) end = in_dim;
        float partial = 0.0f;
        for (size_t j = start + lane; j < end; j += 32) {
            partial += fp8_e4m3_to_f32(w_row[j]) * x[j];
        }
        acc += partial * s_row[g];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ static void k_gemv_nvfp4_e2m1_warp(
    size_t out_dim, size_t in_dim, size_t group_size, size_t groups_per_row,
    const float* __restrict__ x, const uint8_t* __restrict__ w_nvfp4,
    const float* __restrict__ scales, float* __restrict__ y
) {
    size_t row = blockIdx.x;
    unsigned lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    size_t packed_row_bytes = (in_dim + 1u) >> 1;
    const uint8_t* w_row = w_nvfp4 + row * packed_row_bytes;
    const float* s_row = scales + row * groups_per_row;
    float acc = 0.0f;
    for (size_t g = 0; g < groups_per_row; ++g) {
        size_t start = g * group_size;
        size_t end = start + group_size;
        if (end > in_dim) end = in_dim;
        float partial = 0.0f;
        for (size_t j = start + (size_t)lane * 2u; j < end; j += 64u) {
            uint8_t byte = w_row[j >> 1];
            partial += nvfp4_e2m1_to_f32(byte & 0x0Fu) * x[j];
            if (j + 1u < end) {
                partial += nvfp4_e2m1_to_f32(byte >> 4) * x[j + 1u];
            }
        }
        acc += partial * s_row[g];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ static void k_silu_mul_f32(
    size_t n, const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ static void k_wht_blk_f32(size_t n, size_t block_size, float* __restrict__ data) {
    size_t offset = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * block_size;
    if (offset + block_size > n) return;
    float* blk = data + offset;
    for (size_t h = 1; h < block_size; h <<= 1) {
        for (size_t i = 0; i < block_size; i += (h << 1)) {
            for (size_t j = i; j < i + h; ++j) {
                float u = blk[j];
                float v = blk[j + h];
                blk[j] = u + v;
                blk[j + h] = u - v;
            }
        }
    }
    float inv = rsqrtf((float)block_size);
    for (size_t i = 0; i < block_size; ++i) blk[i] *= inv;
}

/* --------------------- Stream & Reusable Scratch State -------------------- */

static cudaStream_t active_stream_unlocked(void) {
    if (!g_exec_stream) {
        if (cudaStreamCreateWithFlags(&g_exec_stream, cudaStreamNonBlocking) != cudaSuccess) {
            return NULL;
        }
    }
    return g_exec_stream;
}

static int ensure_scratch_unlocked(size_t x_bytes, size_t y_bytes, size_t inter_bytes) {
    if (x_bytes > g_scratch_x_cap) {
        size_t next = x_bytes < 65536u ? 65536u : x_bytes * 2u;
        float* buf = NULL;
        if (cudaMalloc((void**)&buf, next) != cudaSuccess) return -1;
        if (g_scratch_x) cudaFree(g_scratch_x);
        g_scratch_x = buf;
        g_scratch_x_cap = next;
    }
    if (y_bytes > g_scratch_y_cap) {
        size_t next = y_bytes < 65536u ? 65536u : y_bytes * 2u;
        float* buf = NULL;
        if (cudaMalloc((void**)&buf, next) != cudaSuccess) return -1;
        if (g_scratch_y) cudaFree(g_scratch_y);
        g_scratch_y = buf;
        g_scratch_y_cap = next;
    }
    if (inter_bytes > g_scratch_inter_cap) {
        size_t next = inter_bytes < 65536u ? 65536u : inter_bytes * 2u;
        float *bg = NULL, *bu = NULL, *ba = NULL;
        if (cudaMalloc((void**)&bg, next) != cudaSuccess ||
            cudaMalloc((void**)&bu, next) != cudaSuccess ||
            cudaMalloc((void**)&ba, next) != cudaSuccess) {
            if (bg) cudaFree(bg);
            if (bu) cudaFree(bu);
            if (ba) cudaFree(ba);
            return -1;
        }
        if (g_scratch_gate) cudaFree(g_scratch_gate);
        if (g_scratch_up) cudaFree(g_scratch_up);
        if (g_scratch_act) cudaFree(g_scratch_act);
        g_scratch_gate = bg;
        g_scratch_up = bu;
        g_scratch_act = ba;
        g_scratch_inter_cap = next;
    }
    return 0;
}

static int ensure_host_call_scratch_unlocked(size_t w_bytes, size_t s_bytes) {
    if (w_bytes > g_scratch_w_cap) {
        size_t next = w_bytes < 262144u ? 262144u : w_bytes * 2u;
        void* buf = NULL;
        if (cudaMalloc(&buf, next) != cudaSuccess) return -1;
        if (g_scratch_w) cudaFree(g_scratch_w);
        g_scratch_w = buf;
        g_scratch_w_cap = next;
    }
    if (s_bytes > g_scratch_s_cap) {
        size_t next = s_bytes < 65536u ? 65536u : s_bytes * 2u;
        float* buf = NULL;
        if (cudaMalloc((void**)&buf, next) != cudaSuccess) return -1;
        if (g_scratch_s) cudaFree(g_scratch_s);
        g_scratch_s = buf;
        g_scratch_s_cap = next;
    }
    return 0;
}

#endif /* PRISM_HAL_CUDA_KERNELS_CUH */
