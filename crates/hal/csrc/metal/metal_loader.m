#ifndef __STDC_WANT_LIB_EXT1__
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#include <dispatch/dispatch.h>
#include "metal_common.h"
#include "metal_quant_desc.h"
#include "metal_runtime_ext_moe.h"
#include "metal_msl_sampling.h"
#include "../prism_ggml_iq_tables.h"

static inline int prism_upload_quant_slot_25(
    const uint8_t* w_ptr,
    const float* s_ptr,
    size_t out_dim,
    size_t in_dim,
    size_t group_size,
    PrismMetalQuantSpec spec,
    id<MTLBuffer> __strong * out_w,
    id<MTLBuffer> __strong * out_s
) {
    if (!w_ptr || !prism_quant_spec_valid_25(spec, in_dim)) return 0;
    size_t w_bytes = prism_quant_weight_bytes_spec_25(out_dim, in_dim, spec);
    if (w_bytes == 0u) return 0;
    id<MTLBuffer> wb = prism_mk_buf(w_ptr, w_bytes);
    if (!wb) return 0;
    id<MTLBuffer> sb = nil;
    if (spec.mode != PRISM_METAL_QUANT_GGML) {
        if (!s_ptr) return 0;
        size_t groups = (in_dim + group_size - 1u) / group_size;
        sb = prism_mk_scales_buf(s_ptr, out_dim * groups, spec);
        if (!sb) return 0;
    }
    *out_w = wb;
    *out_s = sb;
    return 1;
}
#include "metal_msl_core.h"
#include "metal_msl_attn_gdn.h"
#include "metal_msl_ggml.h"
#include "metal_msl_moe_qwen4.h"
#include "metal_msl_fp8_moe_ext.h"
#include "metal_msl_moe_gather.h"
#include "metal_msl_m4_tensor.h"
#include "metal_msl_m4_ggml.h"
#include "metal_msl_qsa.h"
#include "metal_msl_batch_decode.h"
#include "metal_msl_ple_lookup.h"
#include "metal_msl_paged_varlen.h"
#include "metal_msl_varlen_ops.h"
#include "metal_msl_repack.h"
#import "metal_qsa.h"

@implementation PrismMetalLayerBuffers {
    uint32_t _qsaSeqLens[PRISM_MAX_KV_SLOTS];
    uint32_t _q4PleConvCursors[PRISM_MAX_KV_SLOTS];
    BOOL _q4PleNeedsResets[PRISM_MAX_KV_SLOTS];
    uint32_t _q4PleNextPos[PRISM_MAX_KV_SLOTS];
}
- (uint32_t)qsaSeqLenForSlot:(uint32_t)slot {
    return (slot < PRISM_MAX_KV_SLOTS) ? _qsaSeqLens[slot] : 0u;
}
- (void)setQsaSeqLen:(uint32_t)len forSlot:(uint32_t)slot {
    if (slot < PRISM_MAX_KV_SLOTS) _qsaSeqLens[slot] = len;
}
- (uint32_t)q4PleConvCursorForSlot:(uint32_t)slot {
    return (slot < PRISM_MAX_KV_SLOTS) ? _q4PleConvCursors[slot] : 0u;
}
- (void)setQ4PleConvCursor:(uint32_t)cursor forSlot:(uint32_t)slot {
    if (slot < PRISM_MAX_KV_SLOTS) _q4PleConvCursors[slot] = cursor;
}
- (BOOL)q4PleNeedsResetForSlot:(uint32_t)slot {
    return (slot < PRISM_MAX_KV_SLOTS) ? _q4PleNeedsResets[slot] : YES;
}
- (void)setQ4PleNeedsReset:(BOOL)needsReset forSlot:(uint32_t)slot {
    if (slot < PRISM_MAX_KV_SLOTS) _q4PleNeedsResets[slot] = needsReset;
}
- (uint32_t)q4PleNextPosForSlot:(uint32_t)slot {
    return (slot < PRISM_MAX_KV_SLOTS) ? _q4PleNextPos[slot] : 0u;
}
- (void)setQ4PleNextPos:(uint32_t)nextPos forSlot:(uint32_t)slot {
    if (slot < PRISM_MAX_KV_SLOTS) _q4PleNextPos[slot] = nextPos;
}
@end

@implementation PrismMetalGraphModel {
    pthread_mutex_t _modelMutex;
    uint32_t _slotKvHighWater[PRISM_MAX_KV_SLOTS];
}
- (instancetype)init {
    self = [super init];
    if (self) {
        pthread_mutex_init(&_modelMutex, NULL);
        memset(_slotKvHighWater, 0, sizeof(_slotKvHighWater));
    }
    return self;
}
- (void)dealloc {
    prism_ext_moe_free_model_state(self);
    pthread_mutex_destroy(&_modelMutex);
}
- (void)lockModel {
    pthread_mutex_lock(&_modelMutex);
}
- (void)unlockModel {
    pthread_mutex_unlock(&_modelMutex);
}
- (uint32_t)kvHighWaterForSlot:(uint32_t)slot {
    return (slot < PRISM_MAX_KV_SLOTS) ? _slotKvHighWater[slot] : 0u;
}
- (void)recordKvHighWater:(uint32_t)endPos forSlot:(uint32_t)slot {
    if (slot < PRISM_MAX_KV_SLOTS && endPos > _slotKvHighWater[slot]) {
        _slotKvHighWater[slot] = endPos;
    }
}
- (void)resetKvHighWaterForSlot:(uint32_t)slot {
    if (slot < PRISM_MAX_KV_SLOTS) {
        _slotKvHighWater[slot] = 0u;
    }
}
@end

static void metal_volatile_zero_range(id<MTLBuffer> buf, NSUInteger byte_off, NSUInteger len) {
    if (!buf || byte_off >= [buf length] || len == 0u) return;
    NSUInteger rem = [buf length] - byte_off;
    NSUInteger n = (len < rem) ? len : rem;
    uint8_t* p = (uint8_t*)[buf contents] + byte_off;
    (void)memset_s(p, (rsize_t)n, 0, (rsize_t)n);
}

static void metal_volatile_zero_buf(id<MTLBuffer> buf) {
    if (!buf) return;
    metal_volatile_zero_range(buf, 0u, [buf length]);
}

static inline uint32_t prism_resolve_kv_slots(uint32_t raw_slots) {
    if (raw_slots == 0u) return 1u;
    return (raw_slots > PRISM_MAX_KV_SLOTS) ? PRISM_MAX_KV_SLOTS : raw_slots;
}

static inline size_t prism_kv_elem_bytes(uint32_t kv_dtype) {
    return (kv_dtype == PRISM_KV_DTYPE_FP16) ? 2u : 1u;
}

PrismMetalGraphModel* prism_metal_lookup_model(uint64_t model_handle) {
    if (model_handle == 0 || !g_models) return nil;
    pthread_mutex_lock(&g_graph_mutex);
    PrismMetalGraphModel* m = g_models[@(model_handle)];
    pthread_mutex_unlock(&g_graph_mutex);
    return m;
}

id<MTLDevice> g_dev = nil;
id<MTLCommandQueue> g_queue = nil;
id<MTLBuffer> g_iq_table_buf = nil;
id<MTLComputePipelineState> g_p_embed = nil;
id<MTLComputePipelineState> g_p_embed_batch = nil;
id<MTLComputePipelineState> g_p_rmsnorm = nil;
id<MTLComputePipelineState> g_p_rmsnorm_dual = nil;
id<MTLComputePipelineState> g_p_rmsnorm_add = nil;
id<MTLComputePipelineState> g_p_rmsnorm_add_next_norm = nil;
id<MTLComputePipelineState> g_p_gemv_w8 = nil;
id<MTLComputePipelineState> g_p_gemv_w4 = nil;
id<MTLComputePipelineState> g_p_gemm_w8_batch = nil;
id<MTLComputePipelineState> g_p_gemm_w4_batch = nil;
id<MTLComputePipelineState> g_p_gemm_w8_sgmm = nil;
id<MTLComputePipelineState> g_p_gemm_w4_sgmm = nil;
id<MTLComputePipelineState> g_p_gemv_fp8 = nil;
id<MTLComputePipelineState> g_p_gemm_fp8_batch = nil;
id<MTLComputePipelineState> g_p_gemm_fp8_sgmm = nil;
id<MTLComputePipelineState> g_p_gemv_nvfp4 = nil;
id<MTLComputePipelineState> g_p_gemm_nvfp4_batch = nil;
id<MTLComputePipelineState> g_p_gemm_nvfp4_sgmm = nil;
id<MTLComputePipelineState> g_p_gemm_w8_m4 = nil;
id<MTLComputePipelineState> g_p_gemm_w4_m4 = nil;
id<MTLComputePipelineState> g_p_gemm_fp8_m4 = nil;
id<MTLComputePipelineState> g_p_gemm_nvfp4_m4 = nil;
id<MTLComputePipelineState> g_p_gemm_ggml_m4 = nil;
id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_m4 = nil;
id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_m4 = nil;
id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_m4 = nil;
id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_m4_bm16 = nil;
id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_m4_bm16 = nil;
id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_m4_bm16 = nil;
int g_supports_metal4_tensor_ops = 0;
int g_test_disable_m4_tensor_ops = 0;
int g_test_disable_2stage_argmax = 0;
int g_enable_m4_repack_bm16 = 0;
id<MTLComputePipelineState> g_p_gemv_ggml = nil;
id<MTLComputePipelineState> g_p_gemv_q4_k = nil;
id<MTLComputePipelineState> g_p_gemv_q5_k = nil;
id<MTLComputePipelineState> g_p_gemv_q6_k = nil;
id<MTLComputePipelineState> g_p_gemv_q2_k = nil;
id<MTLComputePipelineState> g_p_gemv_q3_k = nil;
id<MTLComputePipelineState> g_p_gemv_iq4_xs = nil;
id<MTLComputePipelineState> g_p_gemv_q8_0 = nil;
id<MTLComputePipelineState> g_p_gemv_q4_0 = nil;
id<MTLComputePipelineState> g_p_gemm_ggml_batch = nil;
id<MTLComputePipelineState> g_p_gemm_q4_k_batch = nil;
id<MTLComputePipelineState> g_p_gemm_q8_0_batch = nil;
id<MTLComputePipelineState> g_p_gemm_q6_k_batch = nil;
id<MTLComputePipelineState> g_p_gemm_q5_k_batch = nil;
id<MTLComputePipelineState> g_p_gemm_q4_0_batch = nil;
id<MTLComputePipelineState> g_p_gemm_f32_batch = nil;
id<MTLComputePipelineState> g_p_gemm_ggml_sgmm = nil;
id<MTLComputePipelineState> g_p_gemm_ggml_sgmm_bm8 = nil;
id<MTLComputePipelineState> g_p_gemm_ggml_sgmm_bm16 = nil;
id<MTLComputePipelineState> g_p_gemv_f16 = nil;
id<MTLComputePipelineState> g_p_gemm_f16_batch = nil;
id<MTLComputePipelineState> g_p_split_q_gate = nil;
id<MTLComputePipelineState> g_p_mul_sigmoid = nil;
id<MTLComputePipelineState> g_p_rope_kv = nil;
id<MTLComputePipelineState> g_p_attn = nil;
id<MTLComputePipelineState> g_p_fd_split = nil;
id<MTLComputePipelineState> g_p_fd_reduce = nil;
id<MTLComputePipelineState> g_p_flash_attn = nil;
id<MTLComputePipelineState> g_p_gdn_conv = nil;
id<MTLComputePipelineState> g_p_gdn_recur = nil;
id<MTLComputePipelineState> g_p_gdn_recur_decode = nil;
id<MTLComputePipelineState> g_p_gdn_chunk = nil;
id<MTLComputePipelineState> g_p_gdn_norm = nil;
id<MTLComputePipelineState> g_p_rope_kv_multi_slot = nil;
id<MTLComputePipelineState> g_p_attn_decode_multi_slot = nil;
id<MTLComputePipelineState> g_p_gdn_conv_multi_slot = nil;
id<MTLComputePipelineState> g_p_gdn_recur_multi_slot = nil;
id<MTLComputePipelineState> g_p_rope_kv_paged_varlen = nil;
id<MTLComputePipelineState> g_p_attn_paged_varlen = nil;
id<MTLComputePipelineState> g_p_attn_paged_varlen_flash = nil;
id<MTLComputePipelineState> g_p_attn_paged_varlen_split = nil;
id<MTLComputePipelineState> g_p_attn_paged_varlen_reduce = nil;
id<MTLComputePipelineState> g_p_gdn_conv_varlen_step = nil;
id<MTLComputePipelineState> g_p_gdn_recur_varlen_step = nil;
id<MTLComputePipelineState> g_p_gdn_conv1d_silu_varlen_seq = nil;
id<MTLComputePipelineState> g_p_gdn_chunk_prefill_varlen = nil;
id<MTLComputePipelineState> g_p_varlen_gather_hc_f32 = nil;
id<MTLComputePipelineState> g_p_gemv_q4_k_repacked = nil;
id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_batch = nil;
id<MTLComputePipelineState> g_p_gemv_q8_0_repacked = nil;
id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_batch = nil;
id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_sgmm_bm8 = nil;
id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_sgmm_bm16 = nil;
id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_sgmm_bm8 = nil;
id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_sgmm_bm16 = nil;
id<MTLComputePipelineState> g_p_gemv_q6_k_repacked = nil;
id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_batch = nil;
id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_sgmm_bm8 = nil;
id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_sgmm_bm16 = nil;
id<MTLComputePipelineState> g_p_act_wht = nil;
id<MTLComputePipelineState> g_p_wht = nil;
id<MTLComputePipelineState> g_p_softcap = nil;
id<MTLComputePipelineState> g_p_argmax = nil;
id<MTLComputePipelineState> g_p_argmax_stage1 = nil;
id<MTLComputePipelineState> g_p_argmax_stage2 = nil;
id<MTLComputePipelineState> g_p_argmax_stage1_batch = nil;
id<MTLComputePipelineState> g_p_argmax_stage2_batch = nil;
id<MTLComputePipelineState> g_p_sample_stage1 = nil;
id<MTLComputePipelineState> g_p_sample_stage2 = nil;
id<MTLComputePipelineState> g_p_sample_stage1_batch = nil;
id<MTLComputePipelineState> g_p_sample_stage2_batch = nil;
id<MTLComputePipelineState> g_p_gemma4_router = nil;
id<MTLComputePipelineState> g_p_gemma4_router_prep = nil;
id<MTLComputePipelineState> g_p_moe_router_gemv = nil;
id<MTLComputePipelineState> g_p_moe_gu_w4 = nil;
id<MTLComputePipelineState> g_p_moe_gu_w8 = nil;
id<MTLComputePipelineState> g_p_moe_dn_w4 = nil;
id<MTLComputePipelineState> g_p_moe_dn_w8 = nil;
id<MTLComputePipelineState> g_p_moe_gu_ext = nil;
id<MTLComputePipelineState> g_p_moe_dn_ext = nil;
id<MTLComputePipelineState> g_p_sparse_moe_router = nil;
id<MTLComputePipelineState> g_p_add_f32 = nil;
id<MTLComputePipelineState> g_p_add_bias_rows_f32 = nil;
id<MTLComputePipelineState> g_p_moe_ext_gate_up_ggml = nil;
id<MTLComputePipelineState> g_p_moe_ext_down_reduce_ggml = nil;
id<MTLComputePipelineState> g_p_gated_shared_add = nil;
id<MTLComputePipelineState> g_p_moe_combine = nil;
id<MTLComputePipelineState> g_p_moe_zero_f32 = nil;
id<MTLComputePipelineState> g_p_gemma4_router_prep_batch = nil;
id<MTLComputePipelineState> g_p_moe_router_gemm_f16 = nil;
id<MTLComputePipelineState> g_p_gemma4_router_batch = nil;
id<MTLComputePipelineState> g_p_sparse_moe_router_batch = nil;
id<MTLComputePipelineState> g_p_moe_bucket_sort = nil;
id<MTLComputePipelineState> g_p_moe_gather_gu = nil;
id<MTLComputePipelineState> g_p_moe_gather_dn_scatter = nil;
id<MTLComputePipelineState> g_p_moe_combine_batch = nil;
id<MTLComputePipelineState> g_p_gated_shared_add_batch = nil;
id<MTLComputePipelineState> g_p_ple_combine = nil;
id<MTLComputePipelineState> g_p_ple_table_lookup = nil;
id<MTLComputePipelineState> g_p_embed_ggml = nil;
id<MTLComputePipelineState> g_p_embed_batch_ggml = nil;
id<MTLComputePipelineState> g_p_copy_wht = nil;
id<MTLComputePipelineState> g_p_q4_embed = nil;
id<MTLComputePipelineState> g_p_q4_hc_norm = nil;
id<MTLComputePipelineState> g_p_q4_hc_down = nil;
id<MTLComputePipelineState> g_p_q4_hc_up = nil;
id<MTLComputePipelineState> g_p_q4_hc_inj = nil;
id<MTLComputePipelineState> g_p_q4_hc_inj_norm = nil;
id<MTLComputePipelineState> g_p_rmsnorm_gather = nil;
id<MTLComputePipelineState> g_p_q4_router = nil;
id<MTLComputePipelineState> g_p_q4_ple = nil;
id<MTLComputePipelineState> g_p_q4_embed_batch = nil;
id<MTLComputePipelineState> g_p_q4_hc_norm_batch = nil;
id<MTLComputePipelineState> g_p_q4_hc_down_batch = nil;
id<MTLComputePipelineState> g_p_q4_hc_up_batch = nil;
id<MTLComputePipelineState> g_p_q4_hc_inj_batch = nil;
id<MTLComputePipelineState> g_p_q4_hc_inj_norm_batch = nil;
id<MTLComputePipelineState> g_p_q4_ple_varlen = nil;
id<MTLComputePipelineState> g_p_qsa_k_append = nil;
id<MTLComputePipelineState> g_p_qsa_block_mean = nil;
id<MTLComputePipelineState> g_p_qsa_select = nil;
id<MTLComputePipelineState> g_p_qsa_sparse_attn = nil;
id<MTLComputePipelineState> g_p_qsa_k_append_varlen = nil;
id<MTLComputePipelineState> g_p_qsa_block_mean_varlen = nil;
id<MTLComputePipelineState> g_p_qsa_select_varlen = nil;
id<MTLComputePipelineState> g_p_qsa_sparse_attn_varlen = nil;
int g_init_done = 0;
int g_init_ok = 0;

NSMutableDictionary<NSNumber*, PrismMetalGraphModel*>* g_models = nil;
uint64_t g_next_model_id = 1;
pthread_mutex_t g_init_mutex = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t g_graph_mutex = PTHREAD_MUTEX_INITIALIZER;

static int ensure_graph_metal(void) {
    pthread_mutex_lock(&g_init_mutex);
    if (g_init_done) {
        int ok = g_init_ok;
        pthread_mutex_unlock(&g_init_mutex);
        return ok;
    }
    g_init_done = 1;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { pthread_mutex_unlock(&g_init_mutex); return 0; }
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) { pthread_mutex_unlock(&g_init_mutex); return 0; }
        NSError* err = nil;
        NSString* mslSource = [NSString stringWithFormat:@"%@%@%@%@%@%@%@%@%@%@%@%@%@",
            kPrismMetalMslCore,
            kPrismMetalMslAttnGdn,
            kPrismMetalMslGgml,
            kPrismMetalMslMoeQwen4,
            kPrismMetalMslFp8MoeExt,
            kPrismMetalMslMoeGatherCommon,
            kPrismMetalMslMoeGather,
            kPrismMetalMslBatchDecode,
            kPrismMetalMslPleLookup,
            kPrismMetalMslPagedVarlen,
            kPrismMetalMslQsa,
            kPrismMetalMslVarlenOps,
            kPrismMetalMslRepack];
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:mslSource options:nil error:&err];
        if (!lib || err) {
            NSLog(@"prism_hal_metal_graph: MSL compile failed: %@", err);
            pthread_mutex_unlock(&g_init_mutex);
            return 0;
        }

        #define LOAD_PSO(var, name) do { \
            id<MTLFunction> fn = [lib newFunctionWithName:@name]; \
            if (!fn) { NSLog(@"prism_hal_metal_graph: missing kernel %@", @name); pthread_mutex_unlock(&g_init_mutex); return 0; } \
            var = [g_dev newComputePipelineStateWithFunction:fn error:&err]; \
            if (!var || err) { NSLog(@"prism_hal_metal_graph: PSO failed %@: %@", @name, err); pthread_mutex_unlock(&g_init_mutex); return 0; } \
        } while (0)
        #define LOAD_PSO_SIMD32(var, name) do { \
            LOAD_PSO(var, name); \
            if (var.threadExecutionWidth != 32u) { \
                NSLog(@"prism_hal_metal_graph: %@ threadExecutionWidth=%lu != 32, disabling specialized PSO", \
                    @name, (unsigned long)var.threadExecutionWidth); \
                var = nil; \
            } \
        } while (0)

        LOAD_PSO(g_p_embed, "g_embed_f16");
        LOAD_PSO(g_p_embed_batch, "g_embed_batch_f16");
        LOAD_PSO(g_p_rmsnorm, "g_rmsnorm_wht");
        LOAD_PSO(g_p_rmsnorm_dual, "g_rmsnorm_wht_dual");
        LOAD_PSO(g_p_rmsnorm_add, "g_rmsnorm_add_residual");
        LOAD_PSO(g_p_rmsnorm_add_next_norm, "g_rmsnorm_add_and_next_norm_wht");
        LOAD_PSO(g_p_gemv_w8, "g_gemv_w8_4sg");
        LOAD_PSO(g_p_gemv_w4, "g_gemv_w4_4sg");
        LOAD_PSO(g_p_gemm_w8_batch, "g_gemm_w8_batch");
        LOAD_PSO(g_p_gemm_w4_batch, "g_gemm_w4_batch");
        LOAD_PSO_SIMD32(g_p_gemm_w8_sgmm, "g_gemm_w8_sgmm");
        LOAD_PSO_SIMD32(g_p_gemm_w4_sgmm, "g_gemm_w4_sgmm");
        LOAD_PSO(g_p_gemv_fp8, "g_gemv_fp8_4sg");
        LOAD_PSO(g_p_gemm_fp8_batch, "g_gemm_fp8_batch");
        LOAD_PSO_SIMD32(g_p_gemm_fp8_sgmm, "g_gemm_fp8_sgmm");
        LOAD_PSO(g_p_gemv_nvfp4, "g_gemv_nvfp4_4sg");
        LOAD_PSO(g_p_gemm_nvfp4_batch, "g_gemm_nvfp4_batch");
        LOAD_PSO_SIMD32(g_p_gemm_nvfp4_sgmm, "g_gemm_nvfp4_sgmm");
        LOAD_PSO_SIMD32(g_p_gemv_ggml, "g_gemv_ggml_4sg");
        LOAD_PSO_SIMD32(g_p_gemv_q4_k, "g_gemv_q4_k");
        LOAD_PSO_SIMD32(g_p_gemv_q5_k, "g_gemv_q5_k");
        LOAD_PSO_SIMD32(g_p_gemv_q6_k, "g_gemv_q6_k");
        LOAD_PSO_SIMD32(g_p_gemv_q2_k, "g_gemv_q2_k");
        LOAD_PSO_SIMD32(g_p_gemv_q3_k, "g_gemv_q3_k");
        LOAD_PSO_SIMD32(g_p_gemv_iq4_xs, "g_gemv_iq4_xs");
        LOAD_PSO_SIMD32(g_p_gemv_q8_0, "g_gemv_q8_0");
        LOAD_PSO_SIMD32(g_p_gemm_q4_k_batch, "g_gemm_q4_k_batch");
        LOAD_PSO_SIMD32(g_p_gemm_q8_0_batch, "g_gemm_q8_0_batch");
        LOAD_PSO_SIMD32(g_p_gemm_q6_k_batch, "g_gemm_q6_k_batch");
        LOAD_PSO_SIMD32(g_p_gemm_q5_k_batch, "g_gemm_q5_k_batch");
        LOAD_PSO_SIMD32(g_p_gemm_q4_0_batch, "g_gemm_q4_0_batch");
        LOAD_PSO_SIMD32(g_p_gemm_f32_batch, "g_gemm_f32_batch");
        LOAD_PSO_SIMD32(g_p_gemv_q4_0, "g_gemv_q4_0");
        LOAD_PSO(g_p_gemm_ggml_batch, "g_gemm_ggml_batch");
        LOAD_PSO_SIMD32(g_p_gemm_ggml_sgmm, "g_gemm_ggml_sgmm");
        LOAD_PSO_SIMD32(g_p_gemm_ggml_sgmm_bm8, "g_gemm_ggml_sgmm_bm8");
        LOAD_PSO_SIMD32(g_p_gemm_ggml_sgmm_bm16, "g_gemm_ggml_sgmm_bm16");
        LOAD_PSO(g_p_gemv_f16, "g_gemv_f16_4sg");
        LOAD_PSO(g_p_gemm_f16_batch, "g_gemm_f16_batch");
        LOAD_PSO(g_p_split_q_gate, "g_split_q_gate");
        LOAD_PSO(g_p_mul_sigmoid, "g_mul_sigmoid");
        LOAD_PSO(g_p_rope_kv, "g_rope_and_kv_append");
        LOAD_PSO(g_p_attn, "g_gqa_attention");
        LOAD_PSO(g_p_fd_split, "g_flash_decode_split");
        LOAD_PSO(g_p_fd_reduce, "g_flash_decode_reduce");
        LOAD_PSO(g_p_flash_attn, "g_flash_attn_prefill");
        LOAD_PSO(g_p_gdn_conv, "g_gdn_conv1d_silu");
        LOAD_PSO(g_p_gdn_recur, "g_gdn_recurrence");
        LOAD_PSO_SIMD32(g_p_gdn_recur_decode, "g_gdn_recurrence_decode");
        LOAD_PSO(g_p_gdn_chunk, "g_gdn_chunk_prefill");
        LOAD_PSO(g_p_gdn_norm, "g_gdn_gated_rmsnorm");
        LOAD_PSO(g_p_act_wht, "g_act_mul_wht");
        LOAD_PSO(g_p_wht, "g_wht_inplace");
        LOAD_PSO(g_p_softcap, "g_softcap_f32");
        LOAD_PSO(g_p_argmax, "g_argmax_f32");
        LOAD_PSO(g_p_argmax_stage1, "g_argmax_f32_stage1");
        LOAD_PSO(g_p_argmax_stage2, "g_argmax_f32_stage2");
        LOAD_PSO(g_p_argmax_stage1_batch, "g_argmax_f32_stage1_batch");
        LOAD_PSO(g_p_argmax_stage2_batch, "g_argmax_f32_stage2_batch");
        LOAD_PSO(g_p_gemma4_router, "g_gemma4_router_topk");
        LOAD_PSO(g_p_gemma4_router_prep, "g_gemma4_router_prep");
        LOAD_PSO(g_p_moe_router_gemv, "g_moe_router_gemv_f16");
        LOAD_PSO(g_p_moe_gu_w4, "g_moe_gate_up_w4_4sg");
        LOAD_PSO(g_p_moe_gu_w8, "g_moe_gate_up_w8_4sg");
        LOAD_PSO(g_p_moe_dn_w4, "g_moe_down_reduce_w4_4sg");
        LOAD_PSO(g_p_moe_dn_w8, "g_moe_down_reduce_w8_4sg");
        LOAD_PSO(g_p_moe_gu_ext, "g_moe_gate_up_ext");
        LOAD_PSO(g_p_moe_dn_ext, "g_moe_down_reduce_ext");
        LOAD_PSO(g_p_sparse_moe_router, "g_sparse_moe_router_topk");
        LOAD_PSO(g_p_add_f32, "g_add_f32");
        LOAD_PSO(g_p_add_bias_rows_f32, "g_add_bias_rows_f32");
        LOAD_PSO(g_p_moe_ext_gate_up_ggml, "g_moe_ext_gate_up_ggml");
        LOAD_PSO(g_p_moe_ext_down_reduce_ggml, "g_moe_ext_down_reduce_ggml");
        LOAD_PSO(g_p_gated_shared_add, "g_gated_shared_expert_add_f32");
        LOAD_PSO(g_p_moe_combine, "g_gemma4_moe_combine_residual");
        LOAD_PSO(g_p_moe_zero_f32, "g_moe_zero_f32");
        LOAD_PSO(g_p_gemma4_router_prep_batch, "g_gemma4_router_prep_batch");
        LOAD_PSO(g_p_moe_router_gemm_f16, "g_moe_router_gemm_f16");
        LOAD_PSO(g_p_gemma4_router_batch, "g_gemma4_router_topk_batch");
        LOAD_PSO(g_p_sparse_moe_router_batch, "g_sparse_moe_router_topk_batch");
        LOAD_PSO(g_p_moe_bucket_sort, "g_moe_bucket_sort");
        LOAD_PSO_SIMD32(g_p_moe_gather_gu, "g_moe_gather_gu");
        LOAD_PSO_SIMD32(g_p_moe_gather_dn_scatter, "g_moe_gather_dn_scatter");
        LOAD_PSO(g_p_moe_combine_batch, "g_gemma4_moe_combine_residual_batch");
        LOAD_PSO(g_p_gated_shared_add_batch, "g_gated_shared_expert_add_f32_batch");
        LOAD_PSO(g_p_ple_combine, "g_gemma4_ple_combine");
        LOAD_PSO(g_p_ple_table_lookup, "g_ple_table_lookup");
        LOAD_PSO(g_p_embed_ggml, "g_embed_ggml");
        LOAD_PSO(g_p_embed_batch_ggml, "g_embed_batch_ggml");
        LOAD_PSO(g_p_copy_wht, "g_copy_wht_f32");
        LOAD_PSO(g_p_q4_embed, "g_qwen4_embed_broadcast");
        LOAD_PSO(g_p_q4_hc_norm, "g_qwen4_hc_group_norm");
        LOAD_PSO(g_p_q4_hc_down, "g_qwen4_hc_down_inj");
        LOAD_PSO(g_p_q4_hc_up, "g_qwen4_hc_up_mix");
        LOAD_PSO(g_p_q4_hc_inj, "g_qwen4_hc_inject");
        LOAD_PSO(g_p_q4_hc_inj_norm, "g_qwen4_hc_inject_and_norm");
        LOAD_PSO(g_p_rmsnorm_gather, "g_rmsnorm_gather");
        LOAD_PSO(g_p_q4_router, "g_qwen4_router_topk");
        LOAD_PSO(g_p_q4_ple, "g_qwen4_ple_apply");
        LOAD_PSO(g_p_q4_ple_varlen, "g_qwen4_ple_apply_varlen");
        LOAD_PSO(g_p_q4_embed_batch, "g_qwen4_embed_broadcast_batch");
        LOAD_PSO(g_p_q4_hc_norm_batch, "g_qwen4_hc_group_norm_batch");
        LOAD_PSO(g_p_q4_hc_down_batch, "g_qwen4_hc_down_inj_batch");
        LOAD_PSO(g_p_q4_hc_up_batch, "g_qwen4_hc_up_mix_batch");
        LOAD_PSO(g_p_q4_hc_inj_batch, "g_qwen4_hc_inject_batch");
        LOAD_PSO(g_p_q4_hc_inj_norm_batch, "g_qwen4_hc_inject_and_norm_batch");
        LOAD_PSO(g_p_qsa_k_append, "g_qsa_k_append");
        LOAD_PSO(g_p_qsa_block_mean, "g_qsa_block_mean_update");
        LOAD_PSO(g_p_qsa_select, "g_qsa_select_tokens");
        LOAD_PSO(g_p_qsa_sparse_attn, "g_qsa_sparse_attn");
        LOAD_PSO_SIMD32(g_p_qsa_k_append_varlen, "g_qsa_k_append_varlen");
        LOAD_PSO(g_p_qsa_block_mean_varlen, "g_qsa_block_mean_update_varlen");
        LOAD_PSO(g_p_qsa_select_varlen, "g_qsa_select_tokens_varlen");
        LOAD_PSO_SIMD32(g_p_qsa_sparse_attn_varlen, "g_qsa_sparse_attn_varlen");
        LOAD_PSO(g_p_rope_kv_multi_slot, "g_rope_kv_multi_slot");
        LOAD_PSO(g_p_attn_decode_multi_slot, "g_attn_decode_multi_slot");
        LOAD_PSO(g_p_gdn_conv_multi_slot, "g_gdn_conv1d_silu_multi_slot");
        LOAD_PSO(g_p_gdn_recur_multi_slot, "g_gdn_recurrence_multi_slot");
        LOAD_PSO_SIMD32(g_p_rope_kv_paged_varlen, "g_rope_kv_paged_varlen");
        LOAD_PSO_SIMD32(g_p_attn_paged_varlen, "g_attn_paged_varlen");
        LOAD_PSO_SIMD32(g_p_attn_paged_varlen_flash, "g_attn_paged_varlen_flash");
        LOAD_PSO_SIMD32(g_p_attn_paged_varlen_split, "g_attn_paged_varlen_split");
        LOAD_PSO(g_p_attn_paged_varlen_reduce, "g_attn_paged_varlen_reduce");
        LOAD_PSO(g_p_gdn_conv_varlen_step, "g_gdn_conv1d_silu_varlen_step");
        LOAD_PSO_SIMD32(g_p_gdn_recur_varlen_step, "g_gdn_recurrence_varlen_step");
        LOAD_PSO(g_p_gdn_conv1d_silu_varlen_seq, "g_gdn_conv1d_silu_varlen_seq");
        LOAD_PSO_SIMD32(g_p_gdn_chunk_prefill_varlen, "g_gdn_chunk_prefill_varlen");
        LOAD_PSO(g_p_varlen_gather_hc_f32, "g_varlen_gather_hc_f32");
        LOAD_PSO_SIMD32(g_p_gemv_q4_k_repacked, "g_gemv_q4_k_repacked");
        LOAD_PSO_SIMD32(g_p_gemm_q4_k_repacked_batch, "g_gemm_q4_k_repacked_batch");
        LOAD_PSO_SIMD32(g_p_gemv_q8_0_repacked, "g_gemv_q8_0_repacked");
        LOAD_PSO_SIMD32(g_p_gemm_q8_0_repacked_batch, "g_gemm_q8_0_repacked_batch");
        LOAD_PSO_SIMD32(g_p_gemm_q4_k_repacked_sgmm_bm8, "g_gemm_q4_k_repacked_sgmm_bm8");
        LOAD_PSO_SIMD32(g_p_gemm_q4_k_repacked_sgmm_bm16, "g_gemm_q4_k_repacked_sgmm_bm16");
        LOAD_PSO_SIMD32(g_p_gemm_q8_0_repacked_sgmm_bm8, "g_gemm_q8_0_repacked_sgmm_bm8");
        LOAD_PSO_SIMD32(g_p_gemm_q8_0_repacked_sgmm_bm16, "g_gemm_q8_0_repacked_sgmm_bm16");
        LOAD_PSO_SIMD32(g_p_gemv_q6_k_repacked, "g_gemv_q6_k_repacked");
        LOAD_PSO_SIMD32(g_p_gemm_q6_k_repacked_batch, "g_gemm_q6_k_repacked_batch");
        LOAD_PSO_SIMD32(g_p_gemm_q6_k_repacked_sgmm_bm8, "g_gemm_q6_k_repacked_sgmm_bm8");
        LOAD_PSO_SIMD32(g_p_gemm_q6_k_repacked_sgmm_bm16, "g_gemm_q6_k_repacked_sgmm_bm16");
        #undef LOAD_PSO_SIMD32
        #undef LOAD_PSO

        err = nil;
        NSString* sampleSrc = [NSString stringWithUTF8String:PRISM_MSL_SAMPLING_SRC];
        id<MTLLibrary> sampleLib = sampleSrc ? [g_dev newLibraryWithSource:sampleSrc options:nil error:&err] : nil;
        if (!sampleLib || err) {
            NSLog(@"prism_hal_metal_graph: sampling MSL compile failed: %@", err);
            pthread_mutex_unlock(&g_init_mutex);
            return 0;
        }
        #define LOAD_SAMPLE_PSO(var, name) do { \
            id<MTLFunction> fn = [sampleLib newFunctionWithName:@name]; \
            if (!fn) { NSLog(@"prism_hal_metal_graph: missing sampling kernel %@", @name); pthread_mutex_unlock(&g_init_mutex); return 0; } \
            var = [g_dev newComputePipelineStateWithFunction:fn error:&err]; \
            if (!var || err || var.threadExecutionWidth != 32u) { \
                NSLog(@"prism_hal_metal_graph: sampling PSO failed %@ (simd=%lu): %@", \
                    @name, (unsigned long)(var ? var.threadExecutionWidth : 0u), err); \
                var = nil; \
                pthread_mutex_unlock(&g_init_mutex); \
                return 0; \
            } \
        } while (0)
        LOAD_SAMPLE_PSO(g_p_sample_stage1, "k_sample_stage1");
        LOAD_SAMPLE_PSO(g_p_sample_stage2, "k_sample_stage2");
        LOAD_SAMPLE_PSO(g_p_sample_stage1_batch, "k_sample_stage1_batch");
        LOAD_SAMPLE_PSO(g_p_sample_stage2_batch, "k_sample_stage2_batch");
        #undef LOAD_SAMPLE_PSO

        /* Optional Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) compile & load */
        g_supports_metal4_tensor_ops = [g_dev respondsToSelector:NSSelectorFromString(@"newMTL4CommandQueue")] ? 1 : 0;
        if (g_supports_metal4_tensor_ops) {
            MTLCompileOptions* m4Opts = [[MTLCompileOptions alloc] init];
            m4Opts.languageVersion = (MTLLanguageVersion)(4u << 16);
            NSError* m4Err = nil;
            NSString* m4Source = [NSString stringWithFormat:@"%@%@", kPrismMetalMslM4Tensor, kPrismMetalMslM4Ggml];
            id<MTLLibrary> m4Lib = [g_dev newLibraryWithSource:m4Source options:m4Opts error:&m4Err];
            if (!m4Lib || m4Err) {
                fprintf(stderr, "prism_hal_metal_graph: Metal 4 TensorOps MSL 4.0 compile failed, falling back to Metal 3 sgmm: %s\n",
                    m4Err ? [[m4Err localizedDescription] UTF8String] : "unknown error");
                g_supports_metal4_tensor_ops = 0;
            } else {
                #define LOAD_M4_PSO(var, name) do { \
                    id<MTLFunction> fn = [m4Lib newFunctionWithName:@name]; \
                    if (!fn) { \
                        fprintf(stderr, "prism_hal_metal_graph: Metal 4 TensorOps missing kernel %s, falling back\n", name); \
                        m4Ok = 0; \
                    } else { \
                        NSError* pErr = nil; \
                        var = [g_dev newComputePipelineStateWithFunction:fn error:&pErr]; \
                        if (!var || pErr || var.threadExecutionWidth != 32u) { \
                            fprintf(stderr, "prism_hal_metal_graph: Metal 4 TensorOps PSO %s failed (%s), falling back\n", \
                                name, pErr ? [[pErr localizedDescription] UTF8String] : "simd width != 32"); \
                            var = nil; \
                            m4Ok = 0; \
                        } \
                    } \
                } while (0)
                int m4Ok = 1;
                LOAD_M4_PSO(g_p_gemm_w8_m4, "g_gemm_w8_m4");
                LOAD_M4_PSO(g_p_gemm_w4_m4, "g_gemm_w4_m4");
                LOAD_M4_PSO(g_p_gemm_fp8_m4, "g_gemm_fp8_m4");
                LOAD_M4_PSO(g_p_gemm_nvfp4_m4, "g_gemm_nvfp4_m4");
                LOAD_M4_PSO(g_p_gemm_ggml_m4, "g_gemm_ggml_m4");
                #define LOAD_M4_OPT_PSO(var, name) do { \
                    id<MTLFunction> fn = [m4Lib newFunctionWithName:@name]; \
                    if (fn) { \
                        NSError* pErr = nil; \
                        var = [g_dev newComputePipelineStateWithFunction:fn error:&pErr]; \
                        if (!var || pErr || var.threadExecutionWidth != 32u) { \
                            fprintf(stderr, "prism_hal_metal_graph: optional Metal 4 PSO %s failed (%s)\n", \
                                name, pErr ? [[pErr localizedDescription] UTF8String] : "simd width != 32"); \
                            var = nil; \
                        } \
                    } \
                } while (0)
                LOAD_M4_OPT_PSO(g_p_gemm_q4_k_repacked_m4, "g_gemm_q4_k_repacked_m4");
                LOAD_M4_OPT_PSO(g_p_gemm_q8_0_repacked_m4, "g_gemm_q8_0_repacked_m4");
                LOAD_M4_OPT_PSO(g_p_gemm_q6_k_repacked_m4, "g_gemm_q6_k_repacked_m4");
                LOAD_M4_OPT_PSO(g_p_gemm_q4_k_repacked_m4_bm16, "g_gemm_q4_k_repacked_m4_bm16");
                LOAD_M4_OPT_PSO(g_p_gemm_q8_0_repacked_m4_bm16, "g_gemm_q8_0_repacked_m4_bm16");
                LOAD_M4_OPT_PSO(g_p_gemm_q6_k_repacked_m4_bm16, "g_gemm_q6_k_repacked_m4_bm16");
                #undef LOAD_M4_OPT_PSO
                #undef LOAD_M4_PSO
                if (!m4Ok) {
                    g_p_gemm_w8_m4 = nil;
                    g_p_gemm_w4_m4 = nil;
                    g_p_gemm_fp8_m4 = nil;
                    g_p_gemm_nvfp4_m4 = nil;
                    g_p_gemm_ggml_m4 = nil;
                    g_supports_metal4_tensor_ops = 0;
                }
            }
        } else {
            fprintf(stderr, "prism_hal_metal_graph: Metal 4 TensorOps unavailable on this GPU, using Metal 3 sgmm\n");
        }

        g_iq_table_buf = [g_dev newBufferWithBytes:prism_ggml_iq_table_blob()
                                            length:PRISM_GGML_IQ_BLOB_BYTES
                                           options:MTLResourceStorageModeShared];
        if (!g_iq_table_buf) {
            NSLog(@"prism_hal_metal_graph: failed to allocate IQ table buffer");
            pthread_mutex_unlock(&g_init_mutex);
            return 0;
        }

        g_models = [[NSMutableDictionary alloc] init];
        g_init_ok = 1;
    }
    pthread_mutex_unlock(&g_init_mutex);
    return g_init_ok;
}

int prism_metal_graph_supports_metal4_tensor_ops(void) {
    return ensure_graph_metal() ? g_supports_metal4_tensor_ops : 0;
}

void prism_metal_test_set_disable_m4(int disable) {
    g_test_disable_m4_tensor_ops = disable ? 1 : 0;
}

void prism_metal_test_set_disable_2stage_argmax(int disable) {
    g_test_disable_2stage_argmax = disable ? 1 : 0;
}

void prism_metal_test_set_enable_m4_repack_bm16(int enable) {
    g_enable_m4_repack_bm16 = enable ? 1 : 0;
}

static id<MTLBuffer> mk_buf(const void* ptr, size_t bytes) {
    return prism_mk_buf(ptr, bytes);
}

static id<MTLBuffer> mk_f16_from_f32(const float* src, size_t count) {
    return prism_mk_f16_buf(src, count);
}

static size_t quant_weight_bytes(size_t out_dim, size_t in_dim, uint32_t is_w4) {
    size_t row_bytes = is_w4 ? ((in_dim + 1u) / 2u) : in_dim;
    return out_dim * row_bytes;
}

static int validate_model_config(const PrismMetalModelConfig* cfg, const PrismMetalLayerDesc* layers, int* out_has_attn, int* out_has_gdn) {
    if (!cfg || !layers) return 0;
    if (cfg->vocab_size == 0 || cfg->hidden_size == 0 || cfg->intermediate_size == 0 ||
        cfg->num_layers == 0 || cfg->max_seq_len == 0 || cfg->group_size == 0 ||
        cfg->quant_mode > PRISM_METAL_QUANT_GGML || cfg->moe_mode > PRISM_METAL_MOE_SQRTSOFTPLUS ||
        cfg->kv_cache_dtype > PRISM_KV_DTYPE_FP8 ||
        !isfinite(cfg->swiglu_limit) || !isfinite(cfg->rope_attn_factor)) {
        return 0;
    }
    if (cfg->rope_inv_freq_len > 0u && !cfg->rope_inv_freq_global && !cfg->rope_inv_freq_local) {
        return 0;
    }
    int has_attn = 0;
    int has_gdn = 0;
    for (uint32_t l = 0; l < cfg->num_layers; ++l) {
        if (layers[l].layer_kind == PRISM_METAL_LAYER_FULL_ATTN) has_attn = 1;
        else if (layers[l].layer_kind == PRISM_METAL_LAYER_LINEAR_GDN) has_gdn = 1;
        else return 0;
    }
    if (has_attn) {
        if (cfg->num_q_heads == 0 || cfg->num_kv_heads == 0 || cfg->head_dim == 0 ||
            cfg->head_dim > 512 || (cfg->head_dim % 2u) != 0 ||
            (cfg->num_q_heads % cfg->num_kv_heads) != 0) {
            return 0;
        }
        if (cfg->partial_rotary_dim > 0 &&
            cfg->partial_rotary_dim != PRISM_METAL_PARTIAL_ROTARY_NOPE &&
            (cfg->partial_rotary_dim > cfg->head_dim || (cfg->partial_rotary_dim % 2u) != 0)) {
            return 0;
        }
    }
    if (has_gdn) {
        if (cfg->gdn_conv_kernel == 0 || cfg->gdn_conv_kernel > 9 ||
            cfg->gdn_num_k_heads == 0 || cfg->gdn_k_head_dim == 0 ||
            cfg->gdn_k_head_dim > 512 || cfg->gdn_num_v_heads == 0 || cfg->gdn_v_head_dim == 0 ||
            (cfg->gdn_num_v_heads % cfg->gdn_num_k_heads) != 0) {
            return 0;
        }
    }
    if (cfg->moe_num_experts > 1024 || cfg->moe_top_k > 16) {
        return 0;
    }
    if (cfg->moe_num_experts > 0 && (cfg->moe_top_k == 0 || cfg->moe_top_k > cfg->moe_num_experts || cfg->moe_inter_dim == 0)) {
        return 0;
    }
    if (cfg->qwen4_hc_lowrank > 512) {
        return 0;
    }
    for (uint32_t l = 0; l < cfg->num_layers; ++l) {
        uint32_t l_hd = layers[l].head_dim ? layers[l].head_dim : cfg->head_dim;
        if (layers[l].layer_kind == PRISM_METAL_LAYER_FULL_ATTN) {
            if (l_hd == 0 || l_hd > 512 || (l_hd % 2u) != 0) return 0;
            uint32_t l_kvh = layers[l].num_kv_heads ? layers[l].num_kv_heads : cfg->num_kv_heads;
            uint32_t q_dim = cfg->num_q_heads * l_hd;
            uint32_t kv_dim = l_kvh * l_hd;
            if (layers[l].q_norm_len != 0u && layers[l].q_norm_len != l_hd && layers[l].q_norm_len != q_dim) {
                return 0;
            }
            if (layers[l].k_norm_len != 0u && layers[l].k_norm_len != l_hd && layers[l].k_norm_len != kv_dim) {
                return 0;
            }
            uint32_t raw_rot = (layers[l].partial_rotary_dim == PRISM_METAL_PARTIAL_ROTARY_INHERIT)
                ? cfg->partial_rotary_dim
                : layers[l].partial_rotary_dim;
            if (raw_rot != PRISM_METAL_PARTIAL_ROTARY_NOPE) {
                if (raw_rot > l_hd || (raw_rot % 2u) != 0) return 0;
                if (cfg->rope_inv_freq_len > 0u) {
                    uint32_t l_rot = (raw_rot > 0u) ? raw_rot : l_hd;
                    const float* tbl = (layers[l].sliding_window > 0u) ? cfg->rope_inv_freq_local : cfg->rope_inv_freq_global;
                    if (tbl != NULL && cfg->rope_inv_freq_len < (l_rot / 2u)) return 0;
                }
            }
        } else {
            if (layers[l].attn_sinks != NULL || layers[l].q_norm_len != 0u || layers[l].k_norm_len != 0u) {
                return 0;
            }
        }
        if (layers[l].moe_split_gate_up != 0u && layers[l].moe_interleaved_gate_up != 0u) {
            return 0;
        }
        if (layers[l].moe_split_gate_up != 0u && layers[l].moe_external_tiered == 0u) {
            return 0;
        }
        if (layers[l].moe_external_tiered != 0u) {
            BOOL is_g4 = (cfg->moe_mode == PRISM_METAL_MOE_GEMMA4_PARALLEL)
                || (cfg->moe_mode == PRISM_METAL_MOE_NONE && cfg->qwen4_hc_count == 0u);
            if (cfg->moe_num_experts == 0u || !layers[l].moe_router_proj_w || is_g4) {
                return 0;
            }
        }
        if (layers[l].kv_source_layer >= 0) {
            uint32_t src = (uint32_t)layers[l].kv_source_layer;
            if (src >= l || layers[src].layer_kind != PRISM_METAL_LAYER_FULL_ATTN) {
                return 0;
            }
        }
    }
    *out_has_attn = has_attn;
    *out_has_gdn = has_gdn;
    return 1;
}

static int init_full_attn_layer(
    PrismMetalLayerBuffers* lb,
    const PrismMetalLayerDesc* d,
    const PrismMetalModelConfig* cfg,
    uint32_t* w4_mask_out,
    PrismMetalSlotQuantTable* slot_tbl
) {
    int is_kv_shared = (d->kv_source_layer >= 0);
    if (!d->q_w || !d->o_w) return 0;
    if (!is_kv_shared && (!d->k_w || !d->v_w)) return 0;
    size_t h = cfg->hidden_size;
    uint32_t l_kv_heads = (d->num_kv_heads > 0u) ? d->num_kv_heads : cfg->num_kv_heads;
    uint32_t l_head_dim = (d->head_dim > 0u) ? d->head_dim : cfg->head_dim;
    uint32_t l_rotary = (d->partial_rotary_dim == 0xFFFFFFFFu) ? cfg->partial_rotary_dim : d->partial_rotary_dim;
    float l_theta = (d->rope_theta > 0.0f) ? d->rope_theta : cfg->rope_theta;
    if (l_kv_heads == 0u || l_head_dim == 0u || l_head_dim > 512u || (l_head_dim & 1u) != 0u) {
        return 0;
    }
    lb.numKvHeads = l_kv_heads;
    lb.headDim = l_head_dim;
    lb.partialRotaryDim = l_rotary;
    lb.ropeTheta = l_theta;
    lb.kvSourceLayer = d->kv_source_layer;

    size_t q_dim = (size_t)cfg->num_q_heads * l_head_dim;
    size_t q_out_dim = cfg->attn_output_gate ? (q_dim * 2u) : q_dim;
    size_t kv_dim = (size_t)l_kv_heads * l_head_dim;
    uint32_t qn_len = d->q_norm_len ? d->q_norm_len : (uint32_t)l_head_dim;
    uint32_t kn_len = d->k_norm_len ? d->k_norm_len : (uint32_t)l_head_dim;
    if ((qn_len != l_head_dim && qn_len != q_dim) ||
        (kn_len != l_head_dim && kn_len != kv_dim)) {
        return 0;
    }
    size_t g_h = (h + cfg->group_size - 1) / cfg->group_size;
    uint32_t init_cap = (d->sliding_window > 0u)
        ? (d->sliding_window + 512u)
        : (cfg->max_seq_len < 4096u ? cfg->max_seq_len : 4096u);
    if (d->sliding_window > 0u && init_cap > cfg->max_seq_len) init_cap = cfg->max_seq_len;
    if (init_cap == 0u) init_cap = 1u;
    uint32_t kv_slots = prism_resolve_kv_slots(cfg->kv_slot_count);
    size_t kv_elem_bytes = prism_kv_elem_bytes(cfg->kv_cache_dtype);
    size_t kv_cache_bytes = (size_t)kv_slots * (size_t)init_cap * kv_dim * kv_elem_bytes;
    size_t kv_scale_bytes = (cfg->kv_cache_dtype == PRISM_KV_DTYPE_INT8)
        ? ((size_t)kv_slots * (size_t)init_cap * l_kv_heads * sizeof(__fp16))
        : 16u;

    PrismMetalQuantSpec sq = prism_resolve_slot_quant(d, SLOT_Q, cfg->quant_mode);
    PrismMetalQuantSpec sk = prism_resolve_slot_quant(d, SLOT_K, cfg->quant_mode);
    PrismMetalQuantSpec sv = prism_resolve_slot_quant(d, SLOT_V, cfg->quant_mode);
    PrismMetalQuantSpec so = prism_resolve_slot_quant(d, SLOT_O, cfg->quant_mode);
    slot_tbl->slots[SLOT_Q] = sq;
    slot_tbl->slots[SLOT_K] = sk;
    slot_tbl->slots[SLOT_V] = sv;
    slot_tbl->slots[SLOT_O] = so;
    *w4_mask_out |= ((sq.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_Q)
        | ((sk.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_K)
        | ((sv.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_V)
        | ((so.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_O);

    if (!is_kv_shared && prism_quant_spec_eq(sq, sk) && prism_quant_spec_eq(sk, sv) &&
        prism_quant_spec_valid_25(sq, h)) {
        const void* w_ptrs[3] = { d->q_w, d->k_w, d->v_w };
        size_t w_szs[3] = {
            prism_quant_weight_bytes_spec_25(q_out_dim, h, sq),
            prism_quant_weight_bytes_spec_25(kv_dim, h, sk),
            prism_quant_weight_bytes_spec_25(kv_dim, h, sv)
        };
        lb.qkvW = prism_mk_concat_raw(w_ptrs, w_szs, 3);
        if (sq.mode != PRISM_METAL_QUANT_GGML) {
            if (!d->q_s || !d->k_s || !d->v_s) return 0;
            const float* s_ptrs[3] = { d->q_s, d->k_s, d->v_s };
            size_t s_cnts[3] = { q_out_dim * g_h, kv_dim * g_h, kv_dim * g_h };
            lb.qkvS = prism_mk_concat_scales_buf(s_ptrs, s_cnts, 3, sq);
        }
        BOOL has_qkv_bias = (d->q_b || d->k_b || d->v_b);
        if (has_qkv_bias) {
            const void* b_ptrs[3] = { d->q_b, d->k_b, d->v_b };
            size_t b_szs[3] = { q_out_dim * sizeof(float), kv_dim * sizeof(float), kv_dim * sizeof(float) };
            lb.qkvB = prism_mk_concat_raw(b_ptrs, b_szs, 3);
        }
        if (lb.qkvW && (sq.mode == PRISM_METAL_QUANT_GGML || lb.qkvS != nil) && (!has_qkv_bias || lb.qkvB != nil)) {
            lb.qkvFused = 1u;
            lb.qkvFusedQuant = sq;
            lb.qkvFusedW4 = (sq.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
        }
    }
    if (!lb.qkvFused) {
        id<MTLBuffer> tmp_w = nil, tmp_s = nil;
        if (!prism_upload_quant_slot_25(d->q_w, d->q_s, q_out_dim, h, cfg->group_size, sq, &tmp_w, &tmp_s)) return 0;
        lb.qW = tmp_w; lb.qS = tmp_s;
        lb.qB = d->q_b ? prism_mk_buf(d->q_b, q_out_dim * sizeof(float)) : nil;
        if (!is_kv_shared) {
            if (!prism_upload_quant_slot_25(d->k_w, d->k_s, kv_dim, h, cfg->group_size, sk, &tmp_w, &tmp_s)) return 0;
            lb.kW = tmp_w; lb.kS = tmp_s;
            lb.kB = d->k_b ? prism_mk_buf(d->k_b, kv_dim * sizeof(float)) : nil;
            if (!prism_upload_quant_slot_25(d->v_w, d->v_s, kv_dim, h, cfg->group_size, sv, &tmp_w, &tmp_s)) return 0;
            lb.vW = tmp_w; lb.vS = tmp_s;
            lb.vB = d->v_b ? prism_mk_buf(d->v_b, kv_dim * sizeof(float)) : nil;
        }
    }
    if (!is_kv_shared) {
        lb.kNorm = d->k_norm ? prism_mk_buf(d->k_norm, (size_t)kn_len * sizeof(float)) : nil;
        if (d->k_norm && !lb.kNorm) return 0;
        lb.kNormLen = d->k_norm ? kn_len : 0u;
        lb.kvCap = init_cap;
        lb.kCache = [g_dev newBufferWithLength:kv_cache_bytes options:MTLResourceStorageModeShared];
        lb.vCache = [g_dev newBufferWithLength:kv_cache_bytes options:MTLResourceStorageModeShared];
        lb.kScale = [g_dev newBufferWithLength:kv_scale_bytes options:MTLResourceStorageModeShared];
        lb.vScale = [g_dev newBufferWithLength:kv_scale_bytes options:MTLResourceStorageModeShared];
        if (!lb.kCache || !lb.vCache || !lb.kScale || !lb.vScale) return 0;
    }
    id<MTLBuffer> ow = nil, os = nil;
    if (!prism_upload_quant_slot_25(d->o_w, d->o_s, h, q_dim, cfg->group_size, so, &ow, &os)) return 0;
    lb.oW = ow; lb.oS = os;
    lb.oB = d->o_b ? prism_mk_buf(d->o_b, h * sizeof(float)) : nil;
    lb.qNorm = d->q_norm ? prism_mk_buf(d->q_norm, (size_t)qn_len * sizeof(float)) : nil;
    if (d->q_norm && !lb.qNorm) return 0;
    lb.qNormLen = d->q_norm ? qn_len : 0u;
    lb.attnSinks = d->attn_sinks ? prism_mk_buf(d->attn_sinks, (size_t)cfg->num_q_heads * sizeof(float)) : nil;
    if (d->attn_sinks && !lb.attnSinks) return 0;
    return 1;
}

static int init_gdn_layer(
    PrismMetalLayerBuffers* lb,
    const PrismMetalLayerDesc* d,
    const PrismMetalModelConfig* cfg,
    uint32_t* w4_mask_out,
    PrismMetalSlotQuantTable* slot_tbl
) {
    if (!d->gdn_in_proj_qkv_w || !d->gdn_in_proj_z_w || !d->gdn_in_proj_a_w ||
        !d->gdn_in_proj_b_w || !d->gdn_out_proj_w ||
        !d->gdn_conv1d_weight || !d->gdn_a_log || !d->gdn_dt_bias || !d->gdn_norm_weight) {
        return 0;
    }
    size_t h = cfg->hidden_size;
    size_t key_dim = (size_t)cfg->gdn_num_k_heads * cfg->gdn_k_head_dim;
    size_t value_dim = (size_t)cfg->gdn_num_v_heads * cfg->gdn_v_head_dim;
    size_t conv_dim = 2u * key_dim + value_dim;
    size_t g_h = (h + cfg->group_size - 1) / cfg->group_size;

    PrismMetalQuantSpec sqkv = prism_resolve_slot_quant(d, SLOT_GDN_QKV, cfg->quant_mode);
    PrismMetalQuantSpec sz = prism_resolve_slot_quant(d, SLOT_GDN_Z, cfg->quant_mode);
    PrismMetalQuantSpec sa = prism_resolve_slot_quant(d, SLOT_GDN_A, cfg->quant_mode);
    PrismMetalQuantSpec sb = prism_resolve_slot_quant(d, SLOT_GDN_B, cfg->quant_mode);
    PrismMetalQuantSpec sout = prism_resolve_slot_quant(d, SLOT_GDN_OUT, cfg->quant_mode);
    slot_tbl->slots[SLOT_GDN_QKV] = sqkv;
    slot_tbl->slots[SLOT_GDN_Z] = sz;
    slot_tbl->slots[SLOT_GDN_A] = sa;
    slot_tbl->slots[SLOT_GDN_B] = sb;
    slot_tbl->slots[SLOT_GDN_OUT] = sout;
    *w4_mask_out |= ((sqkv.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_GDN_QKV)
        | ((sz.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_GDN_Z)
        | ((sa.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_GDN_A)
        | ((sb.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_GDN_B)
        | ((sout.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_GDN_OUT);

    if (prism_quant_spec_eq(sqkv, sz) && prism_quant_spec_eq(sz, sa) &&
        prism_quant_spec_eq(sa, sb) && prism_quant_spec_valid_25(sqkv, h)) {
        const void* w_ptrs[4] = { d->gdn_in_proj_qkv_w, d->gdn_in_proj_z_w, d->gdn_in_proj_a_w, d->gdn_in_proj_b_w };
        size_t w_szs[4] = {
            prism_quant_weight_bytes_spec_25(conv_dim, h, sqkv),
            prism_quant_weight_bytes_spec_25(value_dim, h, sz),
            prism_quant_weight_bytes_spec_25(cfg->gdn_num_v_heads, h, sa),
            prism_quant_weight_bytes_spec_25(cfg->gdn_num_v_heads, h, sb)
        };
        lb.gdnInAllW = prism_mk_concat_raw(w_ptrs, w_szs, 4);
        if (sqkv.mode != PRISM_METAL_QUANT_GGML) {
            if (!d->gdn_in_proj_qkv_s || !d->gdn_in_proj_z_s || !d->gdn_in_proj_a_s || !d->gdn_in_proj_b_s) return 0;
            const float* s_ptrs[4] = { d->gdn_in_proj_qkv_s, d->gdn_in_proj_z_s, d->gdn_in_proj_a_s, d->gdn_in_proj_b_s };
            size_t s_cnts[4] = { conv_dim * g_h, value_dim * g_h, (size_t)cfg->gdn_num_v_heads * g_h, (size_t)cfg->gdn_num_v_heads * g_h };
            lb.gdnInAllS = prism_mk_concat_scales_buf(s_ptrs, s_cnts, 4, sqkv);
        }
        if (lb.gdnInAllW && (sqkv.mode == PRISM_METAL_QUANT_GGML || lb.gdnInAllS != nil)) {
            lb.gdnFused = 1u;
            lb.gdnFusedQuant = sqkv;
            lb.gdnFusedW4 = (sqkv.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
        }
    }
    if (!lb.gdnFused) {
        id<MTLBuffer> tmp_w = nil, tmp_s = nil;
        if (!prism_upload_quant_slot_25(d->gdn_in_proj_qkv_w, d->gdn_in_proj_qkv_s, conv_dim, h, cfg->group_size, sqkv, &tmp_w, &tmp_s)) return 0;
        lb.gdnInQkvW = tmp_w; lb.gdnInQkvS = tmp_s;
        if (!prism_upload_quant_slot_25(d->gdn_in_proj_z_w, d->gdn_in_proj_z_s, value_dim, h, cfg->group_size, sz, &tmp_w, &tmp_s)) return 0;
        lb.gdnInZW = tmp_w; lb.gdnInZS = tmp_s;
        if (!prism_upload_quant_slot_25(d->gdn_in_proj_a_w, d->gdn_in_proj_a_s, cfg->gdn_num_v_heads, h, cfg->group_size, sa, &tmp_w, &tmp_s)) return 0;
        lb.gdnInAW = tmp_w; lb.gdnInAS = tmp_s;
        if (!prism_upload_quant_slot_25(d->gdn_in_proj_b_w, d->gdn_in_proj_b_s, cfg->gdn_num_v_heads, h, cfg->group_size, sb, &tmp_w, &tmp_s)) return 0;
        lb.gdnInBW = tmp_w; lb.gdnInBS = tmp_s;
    }
    id<MTLBuffer> ow = nil, os = nil;
    if (!prism_upload_quant_slot_25(d->gdn_out_proj_w, d->gdn_out_proj_s, h, value_dim, cfg->group_size, sout, &ow, &os)) return 0;
    lb.gdnOutW = ow; lb.gdnOutS = os;
    lb.gdnConv1dW = prism_mk_buf(d->gdn_conv1d_weight, conv_dim * cfg->gdn_conv_kernel * sizeof(float));
    lb.gdnALog = prism_mk_buf(d->gdn_a_log, (size_t)cfg->gdn_num_v_heads * sizeof(float));
    lb.gdnDtBias = prism_mk_buf(d->gdn_dt_bias, (size_t)cfg->gdn_num_v_heads * sizeof(float));
    lb.gdnNormW = prism_mk_buf(d->gdn_norm_weight, (size_t)cfg->gdn_v_head_dim * sizeof(float));

    size_t conv_state_bytes = (cfg->gdn_conv_kernel > 1u)
        ? (conv_dim * (cfg->gdn_conv_kernel - 1u) * sizeof(float))
        : sizeof(float);
    size_t ssm_state_bytes = (size_t)cfg->gdn_num_v_heads * cfg->gdn_k_head_dim * cfg->gdn_v_head_dim * sizeof(float);
    uint32_t kv_slots = prism_resolve_kv_slots(cfg->kv_slot_count);
    lb.convSlotBytes = conv_state_bytes;
    lb.ssmSlotBytes = ssm_state_bytes;
    lb.convState = [g_dev newBufferWithLength:conv_state_bytes * (size_t)kv_slots options:MTLResourceStorageModeShared];
    lb.ssmState = [g_dev newBufferWithLength:ssm_state_bytes * (size_t)kv_slots options:MTLResourceStorageModeShared];
    return (lb.gdnConv1dW && lb.gdnALog && lb.gdnDtBias && lb.gdnNormW && lb.convState && lb.ssmState);
}

uint64_t prism_metal_graph_create(
    const PrismMetalModelConfig* cfg,
    const float* embed_tokens,
    const float* final_norm,
    const uint8_t* lm_head_w,
    const float* lm_head_s,
    uint32_t lm_head_quant_mode,
    const PrismMetalLayerDesc* layers
) {
    int has_attn = 0;
    int has_gdn = 0;
    int allow_deferred_ggml_embed =
        (embed_tokens == NULL && cfg != NULL && (cfg->attn_flags & PRISM_ATTN_FLAG_GGML_EMBED_TABLE) != 0u);
    if ((!embed_tokens && !allow_deferred_ggml_embed) || !final_norm ||
        !validate_model_config(cfg, layers, &has_attn, &has_gdn) || !ensure_graph_metal()) {
        return 0;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = [[PrismMetalGraphModel alloc] init];
        m.cfg = *cfg;
        m.kvSlotCount = prism_resolve_kv_slots(cfg->kv_slot_count);
        m.activeKvSlot = 0u;
        m.kvDtype = cfg->kv_cache_dtype;
        m.queue = [g_dev newCommandQueue];
        if (!m.queue) m.queue = g_queue;
        size_t h = cfg->hidden_size;
        size_t inter = cfg->intermediate_size;
        size_t g_h = (h + cfg->group_size - 1) / cfg->group_size;

        if (embed_tokens != NULL) {
            m.embedF16 = mk_f16_from_f32(embed_tokens, (size_t)cfg->vocab_size * h);
        } else {
            m.embedF16 = nil;
        }
        m.finalNorm = mk_buf(final_norm, h * sizeof(float));
        if ((!m.embedF16 && !allow_deferred_ggml_embed) || !m.finalNorm) return 0;

        if (cfg->rope_inv_freq_len > 0u) {
            size_t tbl_bytes = (size_t)cfg->rope_inv_freq_len * sizeof(float);
            if (cfg->rope_inv_freq_global) {
                m.ropeInvFreqGlobal = prism_mk_buf(cfg->rope_inv_freq_global, tbl_bytes);
                if (!m.ropeInvFreqGlobal) return 0;
            }
            if (cfg->rope_inv_freq_local) {
                m.ropeInvFreqLocal = prism_mk_buf(cfg->rope_inv_freq_local, tbl_bytes);
                if (!m.ropeInvFreqLocal) return 0;
            }
        }

        PrismMetalQuantSpec lm_spec = prism_resolve_lm_head_quant(lm_head_quant_mode, cfg->lm_head_ggml_type);
        m.lmHeadQuant = lm_spec;
        m.lmHeadGroupSize = cfg->group_size;
        m.lmHeadNoWht = NO;
        if (lm_head_w) {
            id<MTLBuffer> lw = nil, ls = nil;
            if (!prism_upload_quant_slot_25(lm_head_w, lm_head_s, cfg->vocab_size, h, cfg->group_size, lm_spec, &lw, &ls)) {
                return 0;
            }
            m.lmHeadW = lw;
            m.lmHeadS = ls;
            m.lmHeadIsW4 = (lm_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
        } else if (embed_tokens != NULL && cfg->vocab_size >= 32768u) {
            size_t vs = cfg->vocab_size;
            uint32_t lm_gs = ((h & 63u) == 0u) ? 64u : (cfg->group_size > 0u ? cfg->group_size : 64u);
            size_t lm_groups = (h + lm_gs - 1u) / lm_gs;
            id<MTLBuffer> lw = [g_dev newBufferWithLength:vs * h options:MTLResourceStorageModeShared];
            id<MTLBuffer> ls = [g_dev newBufferWithLength:vs * lm_groups * sizeof(__fp16) options:MTLResourceStorageModeShared];
            if (lw && ls) {
                int8_t* w_dst = (int8_t*)[lw contents];
                __fp16* s_dst = (__fp16*)[ls contents];
                const size_t rows_per_task = 64u;
                size_t n_tasks = (vs + rows_per_task - 1u) / rows_per_task;
                dispatch_apply(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t task) {
                    size_t r0 = task * rows_per_task;
                    size_t r1 = (r0 + rows_per_task < vs) ? (r0 + rows_per_task) : vs;
                    for (size_t r = r0; r < r1; ++r) {
                        const float* row = embed_tokens + r * h;
                        int8_t* q_row = w_dst + r * h;
                        __fp16* s_row = s_dst + r * lm_groups;
                        for (size_t g = 0u; g < lm_groups; ++g) {
                            size_t st = g * lm_gs;
                            size_t en = (st + lm_gs < h) ? (st + lm_gs) : h;
                            float max_a = 0.0f;
                            for (size_t j = st; j < en; ++j) {
                                float a = fabsf(row[j]);
                                if (a > max_a) max_a = a;
                            }
                            float sc_f = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
                            __fp16 sc_h = (__fp16)sc_f;
                            float inv = ((float)sc_h > 1e-12f) ? (1.0f / (float)sc_h) : 0.0f;
                            if (inv == 0.0f) sc_h = (__fp16)1.0f;
                            s_row[g] = sc_h;
                            for (size_t j = st; j < en; ++j) {
                                long q = lrintf(row[j] * inv);
                                if (q > 127L) q = 127L;
                                if (q < -127L) q = -127L;
                                q_row[j] = (int8_t)q;
                            }
                        }
                    }
                });
                m.lmHeadW = lw;
                m.lmHeadS = ls;
                PrismMetalQuantSpec w8_spec = { PRISM_METAL_QUANT_W8, 0u };
                m.lmHeadQuant = w8_spec;
                m.lmHeadIsW4 = 0u;
                m.lmHeadNoWht = YES;
                m.lmHeadGroupSize = lm_gs;
            }
        }
        float zero_f4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        m.dummyBias = mk_buf(zero_f4, sizeof(zero_f4));
        m.iqTableBuf = g_iq_table_buf;

        NSMutableArray<PrismMetalLayerBuffers*>* arr = [NSMutableArray arrayWithCapacity:cfg->num_layers];
        size_t max_q_dim = (size_t)cfg->num_q_heads * cfg->head_dim;
        size_t max_kv_dim = (size_t)cfg->num_kv_heads * cfg->head_dim;
        uint32_t ext_moe_layers = 0u;
        size_t ext_max_gate = 0u;
        size_t ext_max_up = 0u;
        size_t ext_max_down = 0u;
        for (uint32_t l = 0; l < cfg->num_layers; ++l) {
            const PrismMetalLayerDesc* d = &layers[l];
            BOOL has_dense_mlp = (d->moe_has_dense_mlp != 0u) || (d->gate_w != NULL);
            BOOL has_moe = (cfg->moe_num_experts > 0u && (d->moe_gate_up_w != NULL || d->moe_external_tiered != 0u));
            if (!d->input_norm || !d->post_attn_norm || (!has_dense_mlp && !has_moe)) {
                return 0;
            }
            PrismMetalLayerBuffers* lb = [[PrismMetalLayerBuffers alloc] init];
            lb.nextExtMoeLayerIdx = UINT32_MAX;
            lb.layerKind = d->layer_kind;
            lb.slidingWindow = d->sliding_window;
            lb.layerScalar = (d->layer_scalar > 0.0f) ? d->layer_scalar : 1.0f;
            lb.moeHasDenseMlp = has_dense_mlp ? 1u : 0u;
            uint32_t w4_mask = 0u;
            PrismMetalSlotQuantTable slot_tbl;
            memset(&slot_tbl, 0, sizeof(slot_tbl));
            lb.inputNorm = mk_buf(d->input_norm, h * sizeof(float));
            lb.postAttnNorm = mk_buf(d->post_attn_norm, h * sizeof(float));
            lb.attnPostNorm = d->attn_post_norm ? mk_buf(d->attn_post_norm, h * sizeof(float)) : nil;
            lb.mlpPostNorm = d->mlp_post_norm ? mk_buf(d->mlp_post_norm, h * sizeof(float)) : nil;
            if (!lb.inputNorm || !lb.postAttnNorm) return 0;

            int ok_kind = (d->layer_kind == PRISM_METAL_LAYER_FULL_ATTN)
                ? init_full_attn_layer(lb, d, cfg, &w4_mask, &slot_tbl)
                : init_gdn_layer(lb, d, cfg, &w4_mask, &slot_tbl);
            if (!ok_kind) return 0;
            if (d->layer_kind == PRISM_METAL_LAYER_FULL_ATTN) {
                size_t lq = (size_t)cfg->num_q_heads * lb.headDim;
                size_t lkv = (size_t)lb.numKvHeads * lb.headDim;
                if (lq > max_q_dim) max_q_dim = lq;
                if (lkv > max_kv_dim) max_kv_dim = lkv;
            }

            size_t l_inter = (d->inter_dim > 0u) ? (size_t)d->inter_dim : inter;
            lb.interDim = (uint32_t)l_inter;
            if (has_dense_mlp) {
                if (!d->gate_w || !d->up_w || !d->down_w) return 0;
                PrismMetalQuantSpec sg = prism_resolve_slot_quant(d, SLOT_GATE, cfg->quant_mode);
                PrismMetalQuantSpec su = prism_resolve_slot_quant(d, SLOT_UP, cfg->quant_mode);
                PrismMetalQuantSpec sd = prism_resolve_slot_quant(d, SLOT_DOWN, cfg->quant_mode);
                slot_tbl.slots[SLOT_GATE] = sg;
                slot_tbl.slots[SLOT_UP] = su;
                slot_tbl.slots[SLOT_DOWN] = sd;
                w4_mask |= ((sg.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_GATE)
                    | ((su.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_UP)
                    | ((sd.mode == PRISM_METAL_QUANT_W4_HADAMARD_128 ? 1u : 0u) << SLOT_DOWN);

                if (prism_quant_spec_eq(sg, su) && prism_quant_spec_valid_25(sg, h)) {
                    const void* w_ptrs[2] = { d->gate_w, d->up_w };
                    size_t w_szs[2] = {
                        prism_quant_weight_bytes_spec_25(l_inter, h, sg),
                        prism_quant_weight_bytes_spec_25(l_inter, h, su)
                    };
                    lb.gateUpW = prism_mk_concat_raw(w_ptrs, w_szs, 2);
                    if (sg.mode != PRISM_METAL_QUANT_GGML) {
                        if (!d->gate_s || !d->up_s) return 0;
                        const float* s_ptrs[2] = { d->gate_s, d->up_s };
                        size_t s_cnts[2] = { l_inter * g_h, l_inter * g_h };
                        lb.gateUpS = prism_mk_concat_scales_buf(s_ptrs, s_cnts, 2, sg);
                    }
                    if (lb.gateUpW && (sg.mode == PRISM_METAL_QUANT_GGML || lb.gateUpS != nil)) {
                        lb.gateUpFused = 1u;
                        lb.gateUpFusedQuant = sg;
                        lb.gateUpFusedW4 = (sg.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
                    }
                }
                if (!lb.gateUpFused) {
                    id<MTLBuffer> tmp_w = nil, tmp_s = nil;
                    if (!prism_upload_quant_slot_25(d->gate_w, d->gate_s, l_inter, h, cfg->group_size, sg, &tmp_w, &tmp_s)) return 0;
                    lb.gateW = tmp_w; lb.gateS = tmp_s;
                    if (!prism_upload_quant_slot_25(d->up_w, d->up_s, l_inter, h, cfg->group_size, su, &tmp_w, &tmp_s)) return 0;
                    lb.upW = tmp_w; lb.upS = tmp_s;
                }
                id<MTLBuffer> dw = nil, ds = nil;
                if (!prism_upload_quant_slot_25(d->down_w, d->down_s, h, l_inter, cfg->group_size, sd, &dw, &ds)) return 0;
                lb.downW = dw; lb.downS = ds;
            }
            lb.w4Mask = w4_mask;
            lb.slotQuants = slot_tbl;

            if (cfg->ple_dim > 0u && d->ple_gate_w && d->ple_proj_w && d->ple_post_norm) {
                size_t pd = cfg->ple_dim;
                PrismMetalQuantSpec pg_spec = prism_decode_ple_quant_spec(d->ple_gate_w4);
                PrismMetalQuantSpec pp_spec = prism_decode_ple_quant_spec(d->ple_proj_w4);
                id<MTLBuffer> pgw = nil, pgs = nil, ppw = nil, pps = nil;
                if (!prism_upload_quant_slot_25(d->ple_gate_w, d->ple_gate_s, pd, h, cfg->group_size, pg_spec, &pgw, &pgs)) return 0;
                if (!prism_upload_quant_slot_25(d->ple_proj_w, d->ple_proj_s, h, pd, cfg->group_size, pp_spec, &ppw, &pps)) return 0;
                lb.pleGateW4 = d->ple_gate_w4;
                lb.pleProjW4 = d->ple_proj_w4;
                lb.pleGateW = pgw;
                lb.pleGateS = pgs;
                lb.pleProjW = ppw;
                lb.pleProjS = pps;
                lb.plePostNorm = mk_buf(d->ple_post_norm, h * sizeof(float));
                if (!lb.pleGateW || !lb.pleProjW || !lb.plePostNorm) return 0;
            }

            if (has_moe) {
                size_t ne = cfg->moe_num_experts;
                size_t mi = cfg->moe_inter_dim;
                PrismMetalQuantSpec gu_spec, dn_spec;
                prism_resolve_moe_quants(d, &gu_spec, &dn_spec);
                lb.moeGuQuant = gu_spec;
                lb.moeDnQuant = dn_spec;
                lb.moeIsW4 = (gu_spec.mode == PRISM_METAL_QUANT_W4_HADAMARD_128) ? 1u : 0u;
                lb.moeDownWht = d->moe_down_wht > 0u ? d->moe_down_wht : 1u;
                lb.moeExternalTiered = d->moe_external_tiered ? 1u : 0u;
                lb.moeSplitGateUp = d->moe_split_gate_up ? 1u : 0u;
                lb.moeInterleavedGateUp = d->moe_interleaved_gate_up ? 1u : 0u;
                lb.moeUpGgmlType = d->moe_up_ggml_type;
                PrismMetalQuantSpec up_spec = gu_spec;
                if (d->moe_split_gate_up != 0u && d->moe_up_ggml_type != 0u) {
                    up_spec.mode = PRISM_METAL_QUANT_GGML;
                    up_spec.ggml_type = d->moe_up_ggml_type;
                }
                lb.moeUpQuant = up_spec;
                if (!d->moe_router_proj_w) return 0;
                if (d->moe_external_tiered == 0u && !d->moe_down_w) return 0;
                lb.moeRouterProjF16 = mk_f16_from_f32(d->moe_router_proj_w, ne * h);
                lb.moeRouterBias = d->moe_router_bias ? prism_mk_buf(d->moe_router_bias, ne * sizeof(float)) : nil;
                lb.moeRouterLinearBias = d->moe_router_linear_bias ? prism_mk_buf(d->moe_router_linear_bias, ne * sizeof(float)) : nil;
                lb.moeGateBias = d->moe_gate_bias ? prism_mk_buf(d->moe_gate_bias, ne * mi * sizeof(float)) : nil;
                lb.moeUpBias = d->moe_up_bias ? prism_mk_buf(d->moe_up_bias, ne * mi * sizeof(float)) : nil;
                lb.moeDownBias = d->moe_down_bias ? prism_mk_buf(d->moe_down_bias, ne * h * sizeof(float)) : nil;
                if ((d->moe_router_linear_bias && !lb.moeRouterLinearBias) ||
                    (d->moe_gate_bias && !lb.moeGateBias) ||
                    (d->moe_up_bias && !lb.moeUpBias) ||
                    (d->moe_down_bias && !lb.moeDownBias)) {
                    return 0;
                }
                lb.q4SharedGateF16 = d->moe_shared_expert_gate ? mk_f16_from_f32(d->moe_shared_expert_gate, h) : nil;
                if (d->moe_shared_expert_gate && !lb.q4SharedGateF16) return 0;
                lb.moeRouterScale = d->moe_router_scale ? mk_buf(d->moe_router_scale, h * sizeof(float)) : nil;
                lb.moePerExpertScale = d->moe_per_expert_scale ? mk_buf(d->moe_per_expert_scale, ne * sizeof(float)) : nil;
                lb.moePreNorm2 = d->moe_pre_norm_2 ? mk_buf(d->moe_pre_norm_2, h * sizeof(float)) : nil;
                lb.moePostNorm1 = d->moe_post_norm_1 ? mk_buf(d->moe_post_norm_1, h * sizeof(float)) : nil;
                lb.moePostNorm2 = d->moe_post_norm_2 ? mk_buf(d->moe_post_norm_2, h * sizeof(float)) : nil;
                BOOL is_gemma4_moe = (cfg->moe_mode == PRISM_METAL_MOE_GEMMA4_PARALLEL)
                    || (cfg->moe_mode == PRISM_METAL_MOE_NONE && cfg->qwen4_hc_count == 0u);
                if (d->moe_external_tiered != 0u) {
                    if (is_gemma4_moe || gu_spec.mode != PRISM_METAL_QUANT_GGML ||
                        dn_spec.mode != PRISM_METAL_QUANT_GGML ||
                        (d->moe_split_gate_up != 0u && up_spec.mode != PRISM_METAL_QUANT_GGML)) {
                        return 0;
                    }
                    if (!prism_quant_spec_valid_25(gu_spec, h) || !prism_quant_spec_valid_25(dn_spec, mi) ||
                        (d->moe_split_gate_up != 0u && !prism_quant_spec_valid_25(up_spec, h))) {
                        return 0;
                    }
                    size_t g_rows = d->moe_split_gate_up ? mi : (2u * mi);
                    size_t gb = prism_ext_moe_align256(prism_quant_weight_bytes_spec_25(g_rows, h, gu_spec));
                    size_t ub = d->moe_split_gate_up
                        ? prism_ext_moe_align256(prism_quant_weight_bytes_spec_25(mi, h, up_spec))
                        : 0u;
                    size_t db = prism_ext_moe_align256(prism_quant_weight_bytes_spec_25(h, mi, dn_spec));
                    if (gb == 0u || db == 0u || (d->moe_split_gate_up != 0u && ub == 0u)) return 0;
                    if (gb > ext_max_gate) ext_max_gate = gb;
                    if (ub > ext_max_up) ext_max_up = ub;
                    if (db > ext_max_down) ext_max_down = db;
                    ++ext_moe_layers;
                } else {
                    id<MTLBuffer> mw = nil, ms = nil;
                    if (!prism_upload_quant_slot_25(d->moe_gate_up_w, d->moe_gate_up_s, ne * 2u * mi, h, cfg->group_size, gu_spec, &mw, &ms)) return 0;
                    lb.moeGateUpW = mw; lb.moeGateUpS = ms;
                    if (!prism_upload_quant_slot_25(d->moe_down_w, d->moe_down_s, ne * h, mi, cfg->group_size, dn_spec, &mw, &ms)) return 0;
                    lb.moeDownW = mw; lb.moeDownS = ms;
                }
                if (!lb.moeRouterProjF16) return 0;
                if (is_gemma4_moe &&
                    (!lb.moeRouterScale || !lb.moePerExpertScale || !lb.moePreNorm2 || !lb.moePostNorm1 || !lb.moePostNorm2)) {
                    return 0;
                }
            }
            [arr addObject:lb];
        }
        m.layers = arr;
        uint32_t next_ext_moe_layer = UINT32_MAX;
        for (uint32_t l = cfg->num_layers; l > 0u; --l) {
            uint32_t idx = l - 1u;
            PrismMetalLayerBuffers* lb = arr[idx];
            lb.nextExtMoeLayerIdx = next_ext_moe_layer;
            if (lb.moeExternalTiered != 0u) {
                next_ext_moe_layer = idx;
            }
        }

        const size_t PB = 512u;
        m.bufX = [g_dev newBufferWithLength:PB * h * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufNorm = [g_dev newBufferWithLength:PB * h * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufNormWht = [g_dev newBufferWithLength:PB * h * sizeof(float) options:MTLResourceStorageModeShared];
        if (has_attn) {
            m.bufQ = [g_dev newBufferWithLength:PB * max_q_dim * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufK = [g_dev newBufferWithLength:PB * max_kv_dim * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufV = [g_dev newBufferWithLength:PB * max_kv_dim * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufAttn = [g_dev newBufferWithLength:PB * max_q_dim * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufFdPartO = [g_dev newBufferWithLength:64u * max_q_dim * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufFdPartM = [g_dev newBufferWithLength:64u * (size_t)cfg->num_q_heads * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufFdPartL = [g_dev newBufferWithLength:64u * (size_t)cfg->num_q_heads * sizeof(float) options:MTLResourceStorageModeShared];
            if (!m.bufFdPartO || !m.bufFdPartM || !m.bufFdPartL) return 0;
            if (cfg->attn_output_gate) {
                m.bufQRaw = [g_dev newBufferWithLength:PB * max_q_dim * 2u * sizeof(float) options:MTLResourceStorageModeShared];
                m.bufAttnGate = [g_dev newBufferWithLength:PB * max_q_dim * sizeof(float) options:MTLResourceStorageModeShared];
            }
        }
        if (has_gdn) {
            size_t key_dim = (size_t)cfg->gdn_num_k_heads * cfg->gdn_k_head_dim;
            size_t value_dim = (size_t)cfg->gdn_num_v_heads * cfg->gdn_v_head_dim;
            size_t conv_dim = 2u * key_dim + value_dim;
            m.bufGdnQkv = [g_dev newBufferWithLength:PB * conv_dim * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufGdnZ = [g_dev newBufferWithLength:PB * value_dim * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufGdnA = [g_dev newBufferWithLength:PB * (size_t)cfg->gdn_num_v_heads * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufGdnB = [g_dev newBufferWithLength:PB * (size_t)cfg->gdn_num_v_heads * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufGdnOut = [g_dev newBufferWithLength:PB * value_dim * sizeof(float) options:MTLResourceStorageModeShared];
        }
        size_t max_inter = inter;
        for (PrismMetalLayerBuffers* lb in arr) {
            if (lb.interDim > max_inter) max_inter = lb.interDim;
        }
        m.bufGate = [g_dev newBufferWithLength:PB * max_inter * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufUp = [g_dev newBufferWithLength:PB * max_inter * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufGateUp = [g_dev newBufferWithLength:PB * 2u * max_inter * sizeof(float) options:MTLResourceStorageModeShared];
        if (has_attn) {
            size_t q_out = cfg->attn_output_gate ? (max_q_dim * 2u) : max_q_dim;
            m.bufQkvAll = [g_dev newBufferWithLength:PB * (q_out + 2u * max_kv_dim) * sizeof(float) options:MTLResourceStorageModeShared];
        }
        if (has_gdn) {
            size_t key_dim = (size_t)cfg->gdn_num_k_heads * cfg->gdn_k_head_dim;
            size_t value_dim = (size_t)cfg->gdn_num_v_heads * cfg->gdn_v_head_dim;
            size_t conv_dim = 2u * key_dim + value_dim;
            size_t all_dim = conv_dim + value_dim + 2u * (size_t)cfg->gdn_num_v_heads;
            m.bufGdnAll = [g_dev newBufferWithLength:PB * all_dim * sizeof(float) options:MTLResourceStorageModeShared];
        }
        m.bufAct = [g_dev newBufferWithLength:PB * max_inter * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufLogits = [g_dev newBufferWithLength:(size_t)cfg->vocab_size * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufArgmax = [g_dev newBufferWithLength:PRISM_MAX_KV_SLOTS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufArgmaxScratch = [g_dev newBufferWithLength:64u * (sizeof(float) + sizeof(uint32_t)) options:MTLResourceStorageModeShared];
        m.argmaxScratchRows = m.bufArgmaxScratch ? 1u : 0u;
        m.bufBatchPos = [g_dev newBufferWithLength:PRISM_MAX_KV_SLOTS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufBatchSlots = [g_dev newBufferWithLength:PRISM_MAX_KV_SLOTS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufBatchSampleOut = [g_dev newBufferWithLength:PRISM_MAX_KV_SLOTS * PRISM_METAL_SAMPLE_OUT_WORDS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        uint32_t init_hist_cap = (cfg->max_seq_len < 1024u) ? cfg->max_seq_len : 1024u;
        if (init_hist_cap < 64u) init_hist_cap = 64u;
        uint32_t init_mask_words = (cfg->vocab_size + 31u) / 32u;
        if (init_mask_words < 16u) init_mask_words = 16u;
        m.bufSampleHistory = [g_dev newBufferWithLength:(size_t)init_hist_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.sampleHistoryCap = m.bufSampleHistory ? init_hist_cap : 0u;
        m.bufSampleMask = [g_dev newBufferWithLength:(size_t)init_mask_words * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.sampleMaskWords = m.bufSampleMask ? init_mask_words : 0u;
        m.bufSamplePartVals = [g_dev newBufferWithLength:(size_t)PRISM_METAL_SAMPLE_PART_VALS_LEN * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufSamplePartIdx = [g_dev newBufferWithLength:(size_t)PRISM_METAL_SAMPLE_PART_IDX_LEN * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufSampleOut = [g_dev newBufferWithLength:(size_t)PRISM_METAL_SAMPLE_OUT_WORDS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.bufSampleHistoryB = [g_dev newBufferWithLength:(size_t)init_hist_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.sampleHistoryCapB = m.bufSampleHistoryB ? init_hist_cap : 0u;
        m.bufSampleMaskB = [g_dev newBufferWithLength:(size_t)init_mask_words * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        m.sampleMaskCapB = m.bufSampleMaskB ? init_mask_words : 0u;
        m.bufSampleOutB = [g_dev newBufferWithLength:(size_t)PRISM_METAL_SAMPLE_OUT_WORDS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (cfg->ple_dim > 0u) {
            size_t total_ple = (size_t)cfg->num_layers * cfg->ple_dim;
            m.bufPleTok = [g_dev newBufferWithLength:total_ple * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufPleCtx = [g_dev newBufferWithLength:total_ple * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufPleGate = [g_dev newBufferWithLength:cfg->ple_dim * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufPleAct = [g_dev newBufferWithLength:cfg->ple_dim * sizeof(float) options:MTLResourceStorageModeShared];
            if (!m.bufPleTok || !m.bufPleCtx || !m.bufPleGate || !m.bufPleAct) return 0;
        }
        if (cfg->moe_num_experts > 0u) {
            size_t tk = cfg->moe_top_k > 0u ? cfg->moe_top_k : 1u;
            size_t mi = cfg->moe_inter_dim;
            m.bufMoeTopIdx = [g_dev newBufferWithLength:tk * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            m.bufMoeTopW = [g_dev newBufferWithLength:tk * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufMoeAct = [g_dev newBufferWithLength:tk * mi * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufMoeOut = [g_dev newBufferWithLength:h * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufMoeH1 = [g_dev newBufferWithLength:PB * h * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufMoeRouterIn = [g_dev newBufferWithLength:h * sizeof(float) options:MTLResourceStorageModeShared];
            m.bufMoeRouterLogits = [g_dev newBufferWithLength:(size_t)cfg->moe_num_experts * sizeof(float) options:MTLResourceStorageModeShared];
            if (!m.bufMoeTopIdx || !m.bufMoeTopW || !m.bufMoeAct || !m.bufMoeOut || !m.bufMoeH1 ||
                !m.bufMoeRouterIn || !m.bufMoeRouterLogits) return 0;
            if (ext_moe_layers > 0u) {
                uint64_t total_ext_experts = (uint64_t)ext_moe_layers * (uint64_t)cfg->moe_num_experts;
                uint32_t capped_total = (total_ext_experts > (uint64_t)UINT32_MAX)
                    ? UINT32_MAX
                    : (uint32_t)total_ext_experts;
                if (!prism_ext_moe_alloc_pool(
                        m, g_dev, capped_total, cfg->moe_top_k,
                        ext_max_gate, ext_max_up, ext_max_down)) {
                    return 0;
                }
            }
        }
        if (!m.bufX || !m.bufNorm || !m.bufNormWht || !m.bufGate || !m.bufUp || !m.bufAct ||
            !m.bufLogits || !m.bufArgmax || !m.bufArgmaxScratch ||
            !m.bufSampleHistory || !m.bufSampleMask || !m.bufSamplePartVals ||
            !m.bufSamplePartIdx || !m.bufSampleOut ||
            !m.bufSampleHistoryB || !m.bufSampleMaskB || !m.bufSampleOutB) {
            return 0;
        }

        pthread_mutex_lock(&g_graph_mutex);
        uint64_t handle = g_next_model_id++;
        g_models[@(handle)] = m;
        pthread_mutex_unlock(&g_graph_mutex);
        return handle;
    }
}

void prism_metal_graph_destroy(uint64_t model_handle) {
    if (model_handle == 0 || !g_models) return;
    @autoreleasepool {
        pthread_mutex_lock(&g_graph_mutex);
        PrismMetalGraphModel* m = g_models[@(model_handle)];
        [g_models removeObjectForKey:@(model_handle)];
        pthread_mutex_unlock(&g_graph_mutex);
        if (m) {
            [m lockModel];
            prism_metal_drain_pending_async_locked(m);
            prism_ext_moe_free_model_state(m);
            [m unlockModel];
        }
    }
}

int prism_metal_graph_attach_ple(
    uint64_t model_handle,
    const uint8_t* model_proj_w,
    const float* model_proj_s,
    uint32_t model_proj_w4,
    const float* proj_norm
) {
    if (model_handle == 0 || !g_models || !model_proj_w || !proj_norm) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        if (m.cfg.ple_dim == 0u) {
            [m unlockModel];
            return -1;
        }
        size_t h = m.cfg.hidden_size;
        size_t total_ple = (size_t)m.cfg.num_layers * m.cfg.ple_dim;
        PrismMetalQuantSpec pm_spec = prism_decode_ple_quant_spec(model_proj_w4);
        id<MTLBuffer> pw = nil, ps = nil;
        if (!prism_upload_quant_slot_25(model_proj_w, model_proj_s, total_ple, h, m.cfg.group_size, pm_spec, &pw, &ps)) {
            [m unlockModel];
            return -1;
        }
        m.pleModelProjW4 = model_proj_w4;
        m.pleModelProjW = pw;
        m.pleModelProjS = ps;
        m.pleProjNorm = mk_buf(proj_norm, (size_t)m.cfg.ple_dim * sizeof(float));
        int ok = (m.pleModelProjW && m.pleProjNorm) ? 0 : -1;
        [m unlockModel];
        return ok;
    }
}

int prism_metal_graph_set_ple_tok(
    uint64_t model_handle,
    const float* ple_tok_scaled
) {
    if (model_handle == 0 || !g_models || !ple_tok_scaled) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (!m.bufPleTok || m.cfg.ple_dim == 0u) {
            [m unlockModel];
            return -1;
        }
        size_t bytes = (size_t)m.cfg.num_layers * m.cfg.ple_dim * sizeof(float);
        memcpy([m.bufPleTok contents], ple_tok_scaled, bytes);
        [m unlockModel];
        return 0;
    }
}

static int ple_table_ggml_layout(uint32_t ggml_type, uint32_t* out_block_elems, uint32_t* out_block_bytes) {
    switch (ggml_type) {
        case 0u:  *out_block_elems = 1u;   *out_block_bytes = 4u;   return 1; /* F32 */
        case 1u:  *out_block_elems = 1u;   *out_block_bytes = 2u;   return 1; /* F16 */
        case 30u: *out_block_elems = 1u;   *out_block_bytes = 2u;   return 1; /* BF16 */
        case 2u:  *out_block_elems = 32u;  *out_block_bytes = 18u;  return 1; /* Q4_0 */
        case 3u:  *out_block_elems = 32u;  *out_block_bytes = 20u;  return 1; /* Q4_1 */
        case 6u:  *out_block_elems = 32u;  *out_block_bytes = 22u;  return 1; /* Q5_0 */
        case 7u:  *out_block_elems = 32u;  *out_block_bytes = 24u;  return 1; /* Q5_1 */
        case 8u:  *out_block_elems = 32u;  *out_block_bytes = 34u;  return 1; /* Q8_0 */
        case 10u: *out_block_elems = 256u; *out_block_bytes = 84u;  return 1; /* Q2_K */
        case 11u: *out_block_elems = 256u; *out_block_bytes = 110u; return 1; /* Q3_K */
        case 12u: *out_block_elems = 256u; *out_block_bytes = 144u; return 1; /* Q4_K */
        case 13u: *out_block_elems = 256u; *out_block_bytes = 176u; return 1; /* Q5_K */
        case 14u: *out_block_elems = 256u; *out_block_bytes = 210u; return 1; /* Q6_K */
        default: return 0;
    }
}

int32_t prism_metal_graph_attach_ple_table(
    PrismMetalGraphHandle handle,
    const uint8_t* table_bytes,
    size_t table_byte_len,
    uint32_t num_rows,
    uint32_t ggml_type,
    float embed_scale
) {
    if (handle == 0 || !g_models || !table_bytes || table_byte_len == 0u || num_rows == 0u || !isfinite(embed_scale)) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (m.cfg.ple_dim == 0u || m.cfg.num_layers == 0u) {
            [m unlockModel];
            return -1;
        }
        if (!g_p_ple_table_lookup) {
            [m unlockModel];
            return -2;
        }
        uint32_t be = 0u, bb = 0u;
        if (!ple_table_ggml_layout(ggml_type, &be, &bb)) {
            [m unlockModel];
            return -2;
        }
        uint64_t row_elems = (uint64_t)m.cfg.num_layers * (uint64_t)m.cfg.ple_dim;
        if (row_elems == 0ull || row_elems > (uint64_t)UINT32_MAX || (row_elems % (uint64_t)be) != 0ull) {
            [m unlockModel];
            return -2;
        }
        uint64_t row_bytes = (row_elems / (uint64_t)be) * (uint64_t)bb;
        if (row_bytes == 0ull || (uint64_t)num_rows > UINT64_MAX / row_bytes) {
            [m unlockModel];
            return -1;
        }
        uint64_t required_bytes = (uint64_t)num_rows * row_bytes;
        if ((uint64_t)table_byte_len < required_bytes) {
            [m unlockModel];
            return -1;
        }
        uint64_t max_ws = (uint64_t)[g_dev recommendedMaxWorkingSetSize];
        uint64_t cur_alloc = (uint64_t)[g_dev currentAllocatedSize];
        const uint64_t kHeadroomBytes = 512ull * 1024ull * 1024ull;
        if (max_ws > 0ull) {
            uint64_t prev_bytes = m.pleTableBuf ? (uint64_t)[m.pleTableBuf length] : 0ull;
            uint64_t eff_alloc = (cur_alloc > prev_bytes) ? (cur_alloc - prev_bytes) : 0ull;
            if (eff_alloc >= max_ws || (max_ws - eff_alloc) <= kHeadroomBytes ||
                required_bytes > (max_ws - eff_alloc - kHeadroomBytes)) {
                [m unlockModel];
                return -2;
            }
        }
        id<MTLBuffer> buf = [g_dev newBufferWithBytes:table_bytes
                                               length:(NSUInteger)required_bytes
                                              options:MTLResourceStorageModeShared];
        if (!buf) {
            [m unlockModel];
            return -2;
        }
        m.pleTableBuf = buf;
        m.pleTableNumRows = num_rows;
        m.pleTableGgmlType = ggml_type;
        m.pleTableEmbedScale = embed_scale;
        [m unlockModel];
        return 0;
    }
}

int32_t prism_metal_graph_attach_embed_ggml(
    PrismMetalGraphHandle handle,
    const uint8_t* raw_table,
    size_t raw_bytes,
    uint32_t ggml_type,
    uint32_t reuse_lm_head
) {
    if (handle == 0 || !g_models) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (!g_p_embed_ggml || !g_p_embed_batch_ggml) {
            [m unlockModel];
            return -2;
        }
        uint32_t be = 0u, bb = 0u;
        if (!ple_table_ggml_layout(ggml_type, &be, &bb)) {
            [m unlockModel];
            return -2;
        }
        uint64_t h = (uint64_t)m.cfg.hidden_size;
        uint64_t v = (uint64_t)m.cfg.vocab_size;
        if (h == 0ull || v == 0ull || (h % (uint64_t)be) != 0ull) {
            [m unlockModel];
            return -2;
        }
        uint64_t row_bytes = (h / (uint64_t)be) * (uint64_t)bb;
        if (row_bytes == 0ull || v > UINT64_MAX / row_bytes) {
            [m unlockModel];
            return -1;
        }
        uint64_t required_bytes = v * row_bytes;
        if (reuse_lm_head != 0u) {
            if (!m.lmHeadW || m.lmHeadQuant.mode != PRISM_METAL_QUANT_GGML ||
                m.lmHeadQuant.ggml_type != ggml_type || (uint64_t)[m.lmHeadW length] < required_bytes) {
                [m unlockModel];
                return -1;
            }
            m.embedGgmlW = m.lmHeadW;
            m.embedGgmlType = ggml_type;
            m.embedGgmlReusesLmHead = YES;
            [m unlockModel];
            return 0;
        }
        if (!raw_table || (uint64_t)raw_bytes < required_bytes) {
            [m unlockModel];
            return -1;
        }
        id<MTLBuffer> buf = [g_dev newBufferWithBytes:raw_table
                                               length:(NSUInteger)required_bytes
                                              options:MTLResourceStorageModeShared];
        if (!buf) {
            [m unlockModel];
            return -1;
        }
        m.embedGgmlW = buf;
        m.embedGgmlType = ggml_type;
        m.embedGgmlReusesLmHead = NO;
        if (!m.lmHeadW && !m.embedF16) {
            m.lmHeadW = buf;
            m.lmHeadS = nil;
            PrismMetalQuantSpec ggml_spec = { PRISM_METAL_QUANT_GGML, ggml_type };
            m.lmHeadQuant = ggml_spec;
            m.lmHeadIsW4 = 0u;
            m.lmHeadNoWht = YES;
            m.embedGgmlReusesLmHead = YES;
        }
        [m unlockModel];
        return 0;
    }
}

static int attach_qwen4_ple_on_layer_locked(
    PrismMetalGraphModel* m,
    int32_t ple_layer_idx,
    uint32_t ple_embed_dim,
    uint32_t ple_conv_kernel,
    uint32_t ple_conv_dilation,
    const uint8_t* ple_key_w,
    const float* ple_key_s,
    uint32_t ple_key_w4,
    const uint8_t* ple_val_w,
    const float* ple_val_s,
    uint32_t ple_val_w4,
    const float* ple_norm_key,
    const float* ple_norm_query,
    const float* ple_norm_conv,
    const float* ple_conv_w
) {
    if (ple_layer_idx < 0 || (uint32_t)ple_layer_idx >= m.cfg.num_layers || ple_embed_dim == 0u ||
        ple_conv_kernel == 0u || (ple_conv_kernel > 1u && ple_conv_dilation == 0u) ||
        !ple_key_w || !ple_key_s || !ple_val_w || !ple_val_s ||
        !ple_norm_key || !ple_norm_query || !ple_norm_conv || !ple_conv_w) {
        return -1;
    }
    size_t h = m.cfg.hidden_size;
    size_t hc = m.cfg.qwen4_hc_count;
    size_t hc_h = hc * h;
    size_t pe = ple_embed_dim;
    size_t g_pe = (pe + m.cfg.group_size - 1u) / m.cfg.group_size;
    uint32_t kw4 = ple_key_w4 ? 1u : 0u;
    uint32_t vw4 = ple_val_w4 ? 1u : 0u;
    uint32_t slen = (ple_conv_kernel > 1u) ? ((ple_conv_kernel - 1u) * ple_conv_dilation) : 0u;

    PrismMetalLayerBuffers* lb = m.layers[(uint32_t)ple_layer_idx];
    lb.q4PleEmbedDim = ple_embed_dim;
    lb.q4PleConvKernel = ple_conv_kernel;
    lb.q4PleConvDilation = ple_conv_dilation;
    lb.q4PleStateLen = slen;
    uint32_t kv_slots = prism_resolve_kv_slots(m.cfg.kv_slot_count);
    size_t ring_bytes = (slen > 0u ? (size_t)slen * hc_h : 1u) * sizeof(float);
    lb.q4PleSlotRingBytes = ring_bytes;
    for (uint32_t s = 0u; s < PRISM_MAX_KV_SLOTS; ++s) {
        [lb setQ4PleConvCursor:0u forSlot:s];
        [lb setQ4PleNeedsReset:YES forSlot:s];
        [lb setQ4PleNextPos:0u forSlot:s];
    }
    lb.q4PleKeyW4 = kw4;
    lb.q4PleValW4 = vw4;
    lb.q4PleKeyW = mk_buf(ple_key_w, quant_weight_bytes(hc_h, pe, kw4));
    lb.q4PleKeyS = mk_f16_from_f32(ple_key_s, hc_h * g_pe);
    lb.q4PleValW = mk_buf(ple_val_w, quant_weight_bytes(h, pe, vw4));
    lb.q4PleValS = mk_f16_from_f32(ple_val_s, h * g_pe);
    lb.q4PleNormKey = mk_buf(ple_norm_key, hc_h * sizeof(float));
    lb.q4PleNormQuery = mk_buf(ple_norm_query, hc_h * sizeof(float));
    lb.q4PleNormConv = mk_buf(ple_norm_conv, hc_h * sizeof(float));
    lb.q4PleConvW = mk_buf(ple_conv_w, hc_h * ple_conv_kernel * sizeof(float));
    lb.q4PleConvRing = [g_dev newBufferWithLength:ring_bytes * (size_t)kv_slots options:MTLResourceStorageModeShared];
    if (lb.q4PleConvRing) memset([lb.q4PleConvRing contents], 0, ring_bytes * (size_t)kv_slots);
    lb.q4PleEmbed = [g_dev newBufferWithLength:pe * sizeof(float) options:MTLResourceStorageModeShared];
    if (lb.q4PleEmbed) memset([lb.q4PleEmbed contents], 0, pe * sizeof(float));
    if (!lb.q4PleKeyW || !lb.q4PleKeyS || !lb.q4PleValW || !lb.q4PleValS ||
        !lb.q4PleNormKey || !lb.q4PleNormQuery || !lb.q4PleNormConv || !lb.q4PleConvW ||
        !lb.q4PleConvRing || !lb.q4PleEmbed) {
        lb.hasQ4Ple = NO;
        return -1;
    }
    if (!m.bufQ4PleEmbed || [m.bufQ4PleEmbed length] < pe * sizeof(float)) {
        m.bufQ4PleEmbed = [g_dev newBufferWithLength:pe * sizeof(float) options:MTLResourceStorageModeShared];
        if (m.bufQ4PleEmbed) memset([m.bufQ4PleEmbed contents], 0, pe * sizeof(float));
    }
    if (!m.bufQ4PleKey) {
        m.bufQ4PleKey = [g_dev newBufferWithLength:hc_h * sizeof(float) options:MTLResourceStorageModeShared];
    }
    if (!m.bufQ4PleVal) {
        m.bufQ4PleVal = [g_dev newBufferWithLength:h * sizeof(float) options:MTLResourceStorageModeShared];
    }
    if (!m.bufQ4PleEmbed || !m.bufQ4PleKey || !m.bufQ4PleVal) {
        lb.hasQ4Ple = NO;
        return -1;
    }
    lb.hasQ4Ple = YES;
    if (ple_embed_dim > m.q4PleEmbedDim) {
        m.q4PleEmbedDim = ple_embed_dim;
    }
    return 0;
}

static void rollback_qwen4_attach_locked(PrismMetalGraphModel* m) {
    m.q4FinalHcNorm = nil;
    m.q4FinalHcDownF16 = nil;
    m.q4FinalHcUpF16 = nil;
    m.bufHcStreams = nil;
    m.bufHcNormed = nil;
    m.bufHcLow = nil;
    m.bufHcInject = nil;
    m.bufQ4SharedGate = nil;
    m.q4PleEmbedDim = 0u;
    for (PrismMetalLayerBuffers* lb in m.layers) {
        lb.q4AttnHcNorm = nil;
        lb.q4AttnHcDownF16 = nil;
        lb.q4AttnHcUpF16 = nil;
        lb.q4AttnHcInjF16 = nil;
        lb.q4MlpHcNorm = nil;
        lb.q4MlpHcDownF16 = nil;
        lb.q4MlpHcUpF16 = nil;
        lb.q4MlpHcInjF16 = nil;
        lb.q4SharedGateF16 = nil;
        lb.hasQ4Ple = NO;
        lb.q4PleSlotRingBytes = 0u;
        for (uint32_t s = 0u; s < PRISM_MAX_KV_SLOTS; ++s) {
            [lb setQ4PleConvCursor:0u forSlot:s];
            [lb setQ4PleNeedsReset:NO forSlot:s];
            [lb setQ4PleNextPos:0u forSlot:s];
        }
    }
}

int prism_metal_graph_attach_qwen4(
    uint64_t model_handle,
    const float* final_hc_norm,
    const float* final_hc_down,
    const float* final_hc_up,
    const PrismMetalQwen4LayerDesc* q4_layers,
    int32_t ple_layer_idx,
    uint32_t ple_embed_dim,
    uint32_t ple_conv_kernel,
    uint32_t ple_conv_dilation,
    const uint8_t* ple_key_w,
    const float* ple_key_s,
    uint32_t ple_key_w4,
    const uint8_t* ple_val_w,
    const float* ple_val_s,
    uint32_t ple_val_w4,
    const float* ple_norm_key,
    const float* ple_norm_query,
    const float* ple_norm_conv,
    const float* ple_conv_w
) {
    if (model_handle == 0 || !g_models || !final_hc_norm || !final_hc_down || !final_hc_up || !q4_layers) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        if (m.cfg.qwen4_hc_count == 0u || m.cfg.qwen4_hc_lowrank == 0u || m.cfg.qwen4_hc_lowrank > 512u) {
            [m unlockModel];
            return -1;
        }
        size_t h = m.cfg.hidden_size;
        size_t hc = m.cfg.qwen4_hc_count;
        size_t hc_h = hc * h;
        size_t lr = m.cfg.qwen4_hc_lowrank;
        m.q4FinalHcNorm = mk_buf(final_hc_norm, hc_h * sizeof(float));
        m.q4FinalHcDownF16 = mk_f16_from_f32(final_hc_down, lr * hc_h);
        m.q4FinalHcUpF16 = mk_f16_from_f32(final_hc_up, hc_h * lr);
        m.bufHcStreams = [g_dev newBufferWithLength:hc_h * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufHcNormed = [g_dev newBufferWithLength:hc_h * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufHcLow = [g_dev newBufferWithLength:lr * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufHcInject = [g_dev newBufferWithLength:hc * sizeof(float) options:MTLResourceStorageModeShared];
        m.bufQ4SharedGate = [g_dev newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        if (m.bufQ4SharedGate) *(float*)[m.bufQ4SharedGate contents] = 1.0f;
        if (!m.bufMoeOut) {
            m.bufMoeOut = [g_dev newBufferWithLength:h * sizeof(float) options:MTLResourceStorageModeShared];
            if (m.bufMoeOut) memset([m.bufMoeOut contents], 0, h * sizeof(float));
        }
        if (!m.bufMoeH1) {
            m.bufMoeH1 = [g_dev newBufferWithLength:h * sizeof(float) options:MTLResourceStorageModeShared];
            if (m.bufMoeH1) memset([m.bufMoeH1 contents], 0, h * sizeof(float));
        }
        if (!m.q4FinalHcNorm || !m.q4FinalHcDownF16 || !m.q4FinalHcUpF16 ||
            !m.bufHcStreams || !m.bufHcNormed || !m.bufHcLow || !m.bufHcInject ||
            !m.bufQ4SharedGate || !m.bufMoeOut || !m.bufMoeH1) {
            rollback_qwen4_attach_locked(m);
            [m unlockModel];
            return -1;
        }
        for (uint32_t l = 0; l < m.cfg.num_layers; ++l) {
            const PrismMetalQwen4LayerDesc* qd = &q4_layers[l];
            PrismMetalLayerBuffers* lb = m.layers[l];
            lb.q4AttnHcNorm = mk_buf(qd->attn_hc_norm, hc_h * sizeof(float));
            lb.q4AttnHcDownF16 = mk_f16_from_f32(qd->attn_hc_down, lr * hc_h);
            lb.q4AttnHcUpF16 = mk_f16_from_f32(qd->attn_hc_up, hc_h * lr);
            lb.q4AttnHcInjF16 = mk_f16_from_f32(qd->attn_hc_inject, hc * hc_h);
            lb.q4MlpHcNorm = mk_buf(qd->mlp_hc_norm, hc_h * sizeof(float));
            lb.q4MlpHcDownF16 = mk_f16_from_f32(qd->mlp_hc_down, lr * hc_h);
            lb.q4MlpHcUpF16 = mk_f16_from_f32(qd->mlp_hc_up, hc_h * lr);
            lb.q4MlpHcInjF16 = mk_f16_from_f32(qd->mlp_hc_inject, hc * hc_h);
            if (qd->shared_expert_gate) {
                lb.q4SharedGateF16 = mk_f16_from_f32(qd->shared_expert_gate, h);
                if (!lb.q4SharedGateF16) {
                    rollback_qwen4_attach_locked(m);
                    [m unlockModel];
                    return -1;
                }
            }
            if (!lb.q4AttnHcNorm || !lb.q4AttnHcDownF16 || !lb.q4AttnHcUpF16 || !lb.q4AttnHcInjF16 ||
                !lb.q4MlpHcNorm || !lb.q4MlpHcDownF16 || !lb.q4MlpHcUpF16 || !lb.q4MlpHcInjF16) {
                rollback_qwen4_attach_locked(m);
                [m unlockModel];
                return -1;
            }
        }
        if (ple_layer_idx >= 0) {
            if (attach_qwen4_ple_on_layer_locked(
                    m, ple_layer_idx, ple_embed_dim, ple_conv_kernel, ple_conv_dilation,
                    ple_key_w, ple_key_s, ple_key_w4, ple_val_w, ple_val_s, ple_val_w4,
                    ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_w) != 0) {
                rollback_qwen4_attach_locked(m);
                [m unlockModel];
                return -1;
            }
        }
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_add_qwen4_ple_layer(
    uint64_t model_handle,
    int32_t ple_layer_idx,
    uint32_t ple_embed_dim,
    uint32_t ple_conv_kernel,
    uint32_t ple_conv_dilation,
    const uint8_t* ple_key_w,
    const float* ple_key_s,
    uint32_t ple_key_w4,
    const uint8_t* ple_val_w,
    const float* ple_val_s,
    uint32_t ple_val_w4,
    const float* ple_norm_key,
    const float* ple_norm_query,
    const float* ple_norm_conv,
    const float* ple_conv_w
) {
    if (model_handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        int rc = attach_qwen4_ple_on_layer_locked(
            m, ple_layer_idx, ple_embed_dim, ple_conv_kernel, ple_conv_dilation,
            ple_key_w, ple_key_s, ple_key_w4, ple_val_w, ple_val_s, ple_val_w4,
            ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_w);
        [m unlockModel];
        return rc;
    }
}

int prism_metal_graph_set_qwen4_ple_embed(
    uint64_t model_handle,
    const float* ple_embed
) {
    if (model_handle == 0 || !g_models || !ple_embed) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (!m.bufQ4PleEmbed || m.q4PleEmbedDim == 0u) {
            [m unlockModel];
            return -1;
        }
        memcpy([m.bufQ4PleEmbed contents], ple_embed, (size_t)m.q4PleEmbedDim * sizeof(float));
        for (PrismMetalLayerBuffers* lb in m.layers) {
            if (lb.hasQ4Ple && lb.q4PleEmbed && lb.q4PleEmbedDim > 0u) {
                memcpy([lb.q4PleEmbed contents], ple_embed, (size_t)lb.q4PleEmbedDim * sizeof(float));
                break;
            }
        }
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_set_qwen4_ple_layer_embed(
    uint64_t model_handle,
    int32_t ple_layer_idx,
    const float* ple_embed
) {
    if (model_handle == 0 || !g_models || !ple_embed || ple_layer_idx < 0) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if ((uint32_t)ple_layer_idx >= m.cfg.num_layers) {
            [m unlockModel];
            return -1;
        }
        PrismMetalLayerBuffers* lb = m.layers[(NSUInteger)ple_layer_idx];
        if (!lb.hasQ4Ple || !lb.q4PleEmbed || lb.q4PleEmbedDim == 0u) {
            [m unlockModel];
            return -1;
        }
        memcpy([lb.q4PleEmbed contents], ple_embed, (size_t)lb.q4PleEmbedDim * sizeof(float));
        [m unlockModel];
        return 0;
    }
}

static void reset_kv_slot_locked(PrismMetalGraphModel* m, uint32_t slot_idx, int secure_zero) {
    size_t kv_elem_bytes = prism_kv_elem_bytes(m.kvDtype);
    int reset_active_recurrent = (slot_idx == m.activeKvSlot);
    uint32_t slot_hw = [m kvHighWaterForSlot:slot_idx];
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (secure_zero && lb.layerKind == PRISM_METAL_LAYER_FULL_ATTN && lb.kvSourceLayer < 0) {
            uint32_t zero_tokens = (slot_hw < lb.kvCap) ? slot_hw : lb.kvCap;
            if (zero_tokens > 0u) {
                size_t kv_dim = (size_t)lb.numKvHeads * lb.headDim;
                size_t slot_kv_bytes = (size_t)lb.kvCap * kv_dim * kv_elem_bytes;
                size_t zero_kv_bytes = (size_t)zero_tokens * kv_dim * kv_elem_bytes;
                size_t kv_off = (size_t)slot_idx * slot_kv_bytes;
                metal_volatile_zero_range(lb.kCache, kv_off, zero_kv_bytes);
                metal_volatile_zero_range(lb.vCache, kv_off, zero_kv_bytes);
                if (m.kvDtype == PRISM_KV_DTYPE_INT8) {
                    size_t slot_sc_bytes = (size_t)lb.kvCap * lb.numKvHeads * sizeof(__fp16);
                    size_t zero_sc_bytes = (size_t)zero_tokens * lb.numKvHeads * sizeof(__fp16);
                    size_t sc_off = (size_t)slot_idx * slot_sc_bytes;
                    metal_volatile_zero_range(lb.kScale, sc_off, zero_sc_bytes);
                    metal_volatile_zero_range(lb.vScale, sc_off, zero_sc_bytes);
                }
            }
        }
        if (lb.layerKind == PRISM_METAL_LAYER_LINEAR_GDN) {
            if (lb.convState && lb.convSlotBytes > 0u) {
                size_t conv_off = (size_t)slot_idx * lb.convSlotBytes;
                if (secure_zero) {
                    metal_volatile_zero_range(lb.convState, conv_off, lb.convSlotBytes);
                } else if (conv_off + lb.convSlotBytes <= [lb.convState length]) {
                    memset((uint8_t*)[lb.convState contents] + conv_off, 0, lb.convSlotBytes);
                }
            }
            if (lb.ssmState && lb.ssmSlotBytes > 0u) {
                size_t ssm_off = (size_t)slot_idx * lb.ssmSlotBytes;
                if (secure_zero) {
                    metal_volatile_zero_range(lb.ssmState, ssm_off, lb.ssmSlotBytes);
                } else if (ssm_off + lb.ssmSlotBytes <= [lb.ssmState length]) {
                    memset((uint8_t*)[lb.ssmState contents] + ssm_off, 0, lb.ssmSlotBytes);
                }
            }
        }
        if (lb.hasQ4Ple) {
            if (lb.q4PleConvRing && lb.q4PleSlotRingBytes > 0u) {
                size_t ring_off = (size_t)slot_idx * lb.q4PleSlotRingBytes;
                if (secure_zero) {
                    metal_volatile_zero_range(lb.q4PleConvRing, ring_off, lb.q4PleSlotRingBytes);
                } else if (ring_off + lb.q4PleSlotRingBytes <= [lb.q4PleConvRing length]) {
                    memset((uint8_t*)[lb.q4PleConvRing contents] + ring_off, 0, lb.q4PleSlotRingBytes);
                }
            }
            [lb setQ4PleConvCursor:0u forSlot:slot_idx];
            [lb setQ4PleNeedsReset:YES forSlot:slot_idx];
            [lb setQ4PleNextPos:0u forSlot:slot_idx];
        }
        if (reset_active_recurrent && secure_zero) {
            metal_volatile_zero_buf(lb.convStateShadow);
            metal_volatile_zero_buf(lb.ssmStateShadow);
            metal_volatile_zero_buf(lb.q4PleConvRingShadow);
            metal_volatile_zero_buf(lb.q4PleEmbed);
        }
        prism_qsa_reset_slot_locked(lb, slot_idx, secure_zero);
    }
    if (reset_active_recurrent) {
        if (secure_zero) {
            metal_volatile_zero_buf(m.bufX);
            metal_volatile_zero_buf(m.bufNorm);
            metal_volatile_zero_buf(m.bufNormWht);
            metal_volatile_zero_buf(m.bufQRaw);
            metal_volatile_zero_buf(m.bufQ);
            metal_volatile_zero_buf(m.bufAttnGate);
            metal_volatile_zero_buf(m.bufK);
            metal_volatile_zero_buf(m.bufV);
            metal_volatile_zero_buf(m.bufAttn);
            metal_volatile_zero_buf(m.bufFdPartO);
            metal_volatile_zero_buf(m.bufFdPartM);
            metal_volatile_zero_buf(m.bufFdPartL);
            metal_volatile_zero_buf(m.bufVarlenFdPartO);
            metal_volatile_zero_buf(m.bufVarlenFdPartM);
            metal_volatile_zero_buf(m.bufVarlenFdPartL);
            metal_volatile_zero_buf(m.bufGdnQkv);
            metal_volatile_zero_buf(m.bufGdnZ);
            metal_volatile_zero_buf(m.bufGdnA);
            metal_volatile_zero_buf(m.bufGdnB);
            metal_volatile_zero_buf(m.bufGdnOut);
            metal_volatile_zero_buf(m.bufGate);
            metal_volatile_zero_buf(m.bufUp);
            metal_volatile_zero_buf(m.bufGateUp);
            metal_volatile_zero_buf(m.bufQkvAll);
            metal_volatile_zero_buf(m.bufGdnAll);
            metal_volatile_zero_buf(m.bufAct);
            metal_volatile_zero_buf(m.bufLogits);
            metal_volatile_zero_buf(m.bufArgmax);
            metal_volatile_zero_buf(m.bufArgmaxScratch);
            metal_volatile_zero_buf(m.bufVerifyLogits);
            metal_volatile_zero_buf(m.bufBatchPos);
            metal_volatile_zero_buf(m.bufBatchSlots);
            metal_volatile_zero_buf(m.bufBatchSampleOut);
            metal_volatile_zero_buf(m.bufHcStreams);
            metal_volatile_zero_buf(m.bufHcNormed);
            metal_volatile_zero_buf(m.bufHcLow);
            metal_volatile_zero_buf(m.bufHcInject);
            metal_volatile_zero_buf(m.bufQ4SharedGate);
            metal_volatile_zero_buf(m.bufQ4PleEmbed);
            metal_volatile_zero_buf(m.bufQ4PleKey);
            metal_volatile_zero_buf(m.bufQ4PleVal);
            metal_volatile_zero_buf(m.bufQ4PleBatchEmbed);
            metal_volatile_zero_buf(m.bufQ4PleBatchWht);
            metal_volatile_zero_buf(m.bufQ4PleBatchKey);
            metal_volatile_zero_buf(m.bufQ4PleBatchVal);
            metal_volatile_zero_buf(m.bufRerankOut);
            metal_volatile_zero_buf(m.bufMoeTopIdx);
            metal_volatile_zero_buf(m.bufMoeTopW);
            metal_volatile_zero_buf(m.bufMoeAct);
            metal_volatile_zero_buf(m.bufMoeOut);
            metal_volatile_zero_buf(m.bufMoeH1);
            metal_volatile_zero_buf(m.bufMoeRouterIn);
            metal_volatile_zero_buf(m.bufMoeRouterLogits);
            metal_volatile_zero_buf(m.bufLookaheadTopIdx);
            metal_volatile_zero_buf(m.bufLookaheadTopW);
            metal_volatile_zero_buf(m.bufLookaheadLogits);
            metal_volatile_zero_buf(m.bufMoeExpertOffsets);
            metal_volatile_zero_buf(m.bufMoeSortedPairs);
            metal_volatile_zero_buf(m.bufMoeTileInfo);
            metal_volatile_zero_buf(m.bufMoeIndirect);
            metal_volatile_zero_buf(m.bufPleTok);
            metal_volatile_zero_buf(m.bufPleCtx);
            metal_volatile_zero_buf(m.bufPleGate);
            metal_volatile_zero_buf(m.bufPleAct);
            metal_volatile_zero_buf(m.bufPleTokBatch);
            metal_volatile_zero_buf(m.bufPleTokBatchB);
            metal_volatile_zero_buf(m.bufPleCtxBatch);
            metal_volatile_zero_buf(m.bufPleGateBatch);
            metal_volatile_zero_buf(m.bufPleActBatch);
            metal_volatile_zero_buf(m.bufExtDescs);
            metal_volatile_zero_buf(m.bufSampleHistory);
            metal_volatile_zero_buf(m.bufSampleMask);
            metal_volatile_zero_buf(m.bufSamplePartVals);
            metal_volatile_zero_buf(m.bufSamplePartIdx);
            metal_volatile_zero_buf(m.bufBatchSamplePartVals);
            metal_volatile_zero_buf(m.bufBatchSamplePartIdx);
            metal_volatile_zero_buf(m.bufBatchSampleParams);
            metal_volatile_zero_buf(m.bufSampleOut);
            metal_volatile_zero_buf(m.bufSampleHistoryB);
            metal_volatile_zero_buf(m.bufSampleMaskB);
            metal_volatile_zero_buf(m.bufSampleOutB);
            metal_volatile_zero_buf(m.bufQsaQ);
            metal_volatile_zero_buf(m.bufQsaK);
            metal_volatile_zero_buf(m.bufQsaW);
            metal_volatile_zero_buf(m.bufQsaActiveIdx);
            metal_volatile_zero_buf(m.bufQsaActiveCnt);
            metal_volatile_zero_buf(m.bufQsaBlockScores);
            metal_volatile_zero_buf(m.bufQsaBlockOrder);
            metal_volatile_zero_buf(m.bufQsaCandPos);
            metal_volatile_zero_buf(m.bufQsaCandScore);
            metal_volatile_zero_buf(m.bufQsaSelectedBits);
        }
        m.shadowCaptured = NO;
    }
    if (secure_zero) {
        [m resetKvHighWaterForSlot:slot_idx];
    }
}

int32_t prism_metal_graph_select_kv_slot(PrismMetalGraphHandle handle, uint32_t slot_idx) {
    if (handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (slot_idx >= m.kvSlotCount) {
            [m unlockModel];
            return -1;
        }
        if (m.activeKvSlot != slot_idx) {
            m.activeKvSlot = slot_idx;
            m.shadowCaptured = NO;
            for (PrismMetalLayerBuffers* lb in m.layers) {
                if (lb.hasQ4Ple) {
                    [lb setQ4PleNeedsReset:YES forSlot:slot_idx];
                }
            }
        }
        [m unlockModel];
        return 0;
    }
}

int32_t prism_metal_graph_reset_kv_slot(
    PrismMetalGraphHandle handle,
    uint32_t slot_idx,
    uint32_t secure_zero
) {
    if (handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (slot_idx >= m.kvSlotCount) {
            [m unlockModel];
            return -1;
        }
        reset_kv_slot_locked(m, slot_idx, secure_zero != 0u);
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_set_external_moe_provider(
    uint64_t model_handle,
    PrismExternalMoeFetchFn fetch_fn,
    PrismExternalMoeReleaseFn release_fn,
    void* user_ctx
) {
    if (model_handle == 0 || !g_models) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (fetch_fn == NULL) {
            m.extMoeFetchFn = NULL;
            m.extMoeReleaseFn = NULL;
            m.extMoePrefetchAsyncFn = NULL;
            m.extMoeProviderFlags = 0u;
            m.extMoeUserCtx = NULL;
            [m unlockModel];
            return 0;
        }
        m.extMoeFetchFn = fetch_fn;
        m.extMoeReleaseFn = release_fn;
        m.extMoePrefetchAsyncFn = NULL;
        m.extMoeProviderFlags = 0u;
        m.extMoeUserCtx = user_ctx;
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_set_external_moe_provider_v2(
    uint64_t model_handle,
    const PrismExternalMoeProviderV2Desc* desc
) {
    if (model_handle == 0 || !g_models || !desc ||
        desc->struct_size < (uint32_t)sizeof(PrismExternalMoeProviderV2Desc)) {
        return -1;
    }
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (desc->fetch_fn == NULL) {
            m.extMoeFetchFn = NULL;
            m.extMoeReleaseFn = NULL;
            m.extMoePrefetchAsyncFn = NULL;
            m.extMoeProviderFlags = 0u;
            m.extMoeUserCtx = NULL;
            [m unlockModel];
            return 0;
        }
        m.extMoeFetchFn = desc->fetch_fn;
        m.extMoeReleaseFn = desc->release_fn;
        m.extMoePrefetchAsyncFn = desc->prefetch_async_fn;
        m.extMoeProviderFlags = desc->flags;
        m.extMoeUserCtx = desc->user_ctx;
        [m unlockModel];
        return 0;
    }
}

int prism_metal_graph_set_external_moe_pool_limit(
    uint64_t model_handle,
    uint32_t max_slots
) {
    if (model_handle == 0 || !g_models || max_slots == 0u) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        if (!m.hasExtTieredMoe || !m.extMoeState || m.cfg.moe_top_k == 0u) {
            [m unlockModel];
            return -1;
        }
        PrismMetalExtMoeState* st = (PrismMetalExtMoeState*)m.extMoeState;
        uint32_t clamped = max_slots;
        if (clamped < m.cfg.moe_top_k) clamped = m.cfg.moe_top_k;
        if (clamped > st->pool_alloc_slots) clamped = st->pool_alloc_slots;
        m.extPoolNumSlots = clamped;
        prism_ext_moe_reset_cache_slots(st, clamped);
        [m unlockModel];
        return 0;
    }
}

void prism_metal_graph_reset_kv(uint64_t model_handle, int secure_zero) {
    if (model_handle == 0 || !g_models) return;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(model_handle);
        if (m) {
            [m lockModel];
            prism_metal_drain_pending_async_locked(m);
            reset_kv_slot_locked(m, m.activeKvSlot, secure_zero);
            [m unlockModel];
        }
    }
}

int prism_metal_ensure_kv_capacity(PrismMetalGraphModel* m, uint32_t required_len) {
    return prism_metal_ensure_kv_capacity_ex(m, required_len, 0);
}

int prism_metal_ensure_kv_capacity_ex(PrismMetalGraphModel* m, uint32_t required_len, int include_swa) {
    if (required_len > m.cfg.max_seq_len) return 0;
    NSUInteger n_layers = [m.layers count];
    NSMutableArray* pending_idx = [NSMutableArray array];
    NSMutableArray* pending_cap = [NSMutableArray array];
    NSMutableArray* pending_k = [NSMutableArray array];
    NSMutableArray* pending_v = [NSMutableArray array];
    NSMutableArray* pending_ks = [NSMutableArray array];
    NSMutableArray* pending_vs = [NSMutableArray array];

    /* Phase 1: allocate all new KV buffers before mutating any layer (atomic rollback on OOM). */
    for (NSUInteger i = 0; i < n_layers; ++i) {
        PrismMetalLayerBuffers* lb = m.layers[i];
        if (lb.layerKind != PRISM_METAL_LAYER_FULL_ATTN || lb.kvSourceLayer >= 0 || (!include_swa && lb.slidingWindow > 0u)) {
            continue;
        }
        if (required_len <= lb.kvCap) continue;
        uint32_t new_cap = lb.kvCap > 0u ? lb.kvCap : 4096u;
        while (new_cap < required_len) {
            if (new_cap >= m.cfg.max_seq_len / 2u) { new_cap = m.cfg.max_seq_len; break; }
            new_cap *= 2u;
        }
        if (new_cap > m.cfg.max_seq_len) new_cap = m.cfg.max_seq_len;
        size_t kv_dim = (size_t)lb.numKvHeads * lb.headDim;
        uint32_t kv_slots = (m.kvSlotCount > 0u) ? m.kvSlotCount : 1u;
        size_t kv_elem_bytes = prism_kv_elem_bytes(m.kvDtype);
        size_t new_kv_bytes = (size_t)kv_slots * (size_t)new_cap * kv_dim * kv_elem_bytes;
        size_t new_sc_bytes = (m.kvDtype == PRISM_KV_DTYPE_INT8)
            ? ((size_t)kv_slots * (size_t)new_cap * lb.numKvHeads * sizeof(__fp16))
            : 16u;
        id<MTLBuffer> nk = [g_dev newBufferWithLength:new_kv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> nv = [g_dev newBufferWithLength:new_kv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> nks = [g_dev newBufferWithLength:new_sc_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> nvs = [g_dev newBufferWithLength:new_sc_bytes options:MTLResourceStorageModeShared];
        if (!nk || !nv || !nks || !nvs) {
            return 0;
        }
        [pending_idx addObject:@(i)];
        [pending_cap addObject:@(new_cap)];
        [pending_k addObject:nk];
        [pending_v addObject:nv];
        [pending_ks addObject:nks];
        [pending_vs addObject:nvs];
    }

    /* Phase 2: copy existing KV contents and commit pointers atomically. */
    for (NSUInteger p = 0; p < [pending_idx count]; ++p) {
        PrismMetalLayerBuffers* lb = m.layers[[pending_idx[p] unsignedIntegerValue]];
        uint32_t new_cap = [pending_cap[p] unsignedIntValue];
        id<MTLBuffer> nk = pending_k[p];
        id<MTLBuffer> nv = pending_v[p];
        id<MTLBuffer> nks = pending_ks[p];
        id<MTLBuffer> nvs = pending_vs[p];
        if (lb.kCache && lb.kvCap > 0u) {
            size_t kv_dim = (size_t)lb.numKvHeads * lb.headDim;
            uint32_t kv_slots = (m.kvSlotCount > 0u) ? m.kvSlotCount : 1u;
            size_t kv_elem_bytes = prism_kv_elem_bytes(m.kvDtype);
            size_t old_slot_kv = (size_t)lb.kvCap * kv_dim * kv_elem_bytes;
            size_t new_slot_kv = (size_t)new_cap * kv_dim * kv_elem_bytes;
            size_t old_slot_sc = (size_t)lb.kvCap * lb.numKvHeads * sizeof(__fp16);
            size_t new_slot_sc = (size_t)new_cap * lb.numKvHeads * sizeof(__fp16);
            for (uint32_t s = 0u; s < kv_slots; ++s) {
                memcpy(
                    (uint8_t*)[nk contents] + (size_t)s * new_slot_kv,
                    (const uint8_t*)[lb.kCache contents] + (size_t)s * old_slot_kv,
                    old_slot_kv);
                memcpy(
                    (uint8_t*)[nv contents] + (size_t)s * new_slot_kv,
                    (const uint8_t*)[lb.vCache contents] + (size_t)s * old_slot_kv,
                    old_slot_kv);
                if (m.kvDtype == PRISM_KV_DTYPE_INT8) {
                    memcpy(
                        (uint8_t*)[nks contents] + (size_t)s * new_slot_sc,
                        (const uint8_t*)[lb.kScale contents] + (size_t)s * old_slot_sc,
                        old_slot_sc);
                    memcpy(
                        (uint8_t*)[nvs contents] + (size_t)s * new_slot_sc,
                        (const uint8_t*)[lb.vScale contents] + (size_t)s * old_slot_sc,
                        old_slot_sc);
                }
            }
        }
        lb.kCache = nk;
        lb.vCache = nv;
        lb.kScale = nks;
        lb.vScale = nvs;
        lb.kvCap = new_cap;
    }
    return prism_qsa_ensure_cap_locked(m, required_len);
}

int32_t prism_metal_graph_attach_qsa_layer(
    PrismMetalGraphHandle handle,
    const PrismQsaLayerDesc* desc
) {
    if (handle == 0 || !g_models || !desc) return -1;
    @autoreleasepool {
        PrismMetalGraphModel* m = prism_metal_lookup_model(handle);
        if (!m) return -1;
        [m lockModel];
        prism_metal_drain_pending_async_locked(m);
        int rc = prism_qsa_attach_layer_locked(m, desc);
        [m unlockModel];
        return rc;
    }
}

