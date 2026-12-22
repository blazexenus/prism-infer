#ifndef PRISM_HAL_METAL_COMMON_H
#define PRISM_HAL_METAL_COMMON_H

#ifndef __STDC_WANT_LIB_EXT1__
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../prism_hal_metal_graph.h"
#include <math.h>
#include <pthread.h>
#include <string.h>

enum {
    SLOT_Q = 0,
    SLOT_K = 1,
    SLOT_V = 2,
    SLOT_O = 3,
    SLOT_GDN_QKV = 4,
    SLOT_GDN_Z = 5,
    SLOT_GDN_A = 6,
    SLOT_GDN_B = 7,
    SLOT_GDN_OUT = 8,
    SLOT_GATE = 9,
    SLOT_UP = 10,
    SLOT_DOWN = 11
};

typedef struct {
    uint32_t mode;
    uint32_t ggml_type;
} PrismMetalQuantSpec;

static inline PrismMetalQuantSpec prism_decode_ple_quant_spec(uint32_t raw) {
    PrismMetalQuantSpec s;
    if (PRISM_METAL_SLOT_IS_SET(raw)) {
        s.mode = PRISM_METAL_SLOT_MODE(raw);
        s.ggml_type = PRISM_METAL_SLOT_GGML_TYPE(raw);
    } else {
        s.mode = raw ? PRISM_METAL_QUANT_W4_HADAMARD_128 : PRISM_METAL_QUANT_W8;
        s.ggml_type = 0u;
    }
    return s;
}

typedef struct {
    PrismMetalQuantSpec slots[12];
} PrismMetalSlotQuantTable;

@interface PrismMetalLayerBuffers : NSObject
@property (nonatomic, assign) uint32_t layerKind;
@property (nonatomic, assign) uint32_t slidingWindow;
@property (nonatomic, assign) uint32_t w4Mask;
@property (nonatomic, assign) PrismMetalSlotQuantTable slotQuants;
@property (nonatomic, assign) uint32_t numKvHeads;
@property (nonatomic, assign) uint32_t headDim;
@property (nonatomic, assign) uint32_t partialRotaryDim;
@property (nonatomic, assign) float ropeTheta;
@property (nonatomic, assign) float layerScalar;
@property (nonatomic, strong) id<MTLBuffer> inputNorm;
@property (nonatomic, strong) id<MTLBuffer> attnPostNorm;
@property (nonatomic, strong) id<MTLBuffer> mlpPostNorm;
/* Full-Attention */
@property (nonatomic, strong) id<MTLBuffer> qW;
@property (nonatomic, strong) id<MTLBuffer> qS;
@property (nonatomic, strong) id<MTLBuffer> qB;
@property (nonatomic, strong) id<MTLBuffer> kW;
@property (nonatomic, strong) id<MTLBuffer> kS;
@property (nonatomic, strong) id<MTLBuffer> kB;
@property (nonatomic, strong) id<MTLBuffer> vW;
@property (nonatomic, strong) id<MTLBuffer> vS;
@property (nonatomic, strong) id<MTLBuffer> vB;
@property (nonatomic, strong) id<MTLBuffer> oW;
@property (nonatomic, strong) id<MTLBuffer> oS;
@property (nonatomic, strong) id<MTLBuffer> oB;
@property (nonatomic, strong) id<MTLBuffer> qNorm;
@property (nonatomic, strong) id<MTLBuffer> kNorm;
@property (nonatomic, strong) id<MTLBuffer> attnSinks;
@property (nonatomic, assign) uint32_t qNormLen;
@property (nonatomic, assign) uint32_t kNormLen;
@property (nonatomic, strong) id<MTLBuffer> kCache;
@property (nonatomic, strong) id<MTLBuffer> vCache;
@property (nonatomic, strong) id<MTLBuffer> kScale;
@property (nonatomic, strong) id<MTLBuffer> vScale;
@property (nonatomic, assign) uint32_t kvCap;
@property (nonatomic, strong) id<MTLBuffer> pagedKCache;
@property (nonatomic, strong) id<MTLBuffer> pagedVCache;
@property (nonatomic, strong) id<MTLBuffer> pagedKScale;
@property (nonatomic, strong) id<MTLBuffer> pagedVScale;
@property (nonatomic, assign) uint32_t pagedBlockSize;
@property (nonatomic, assign) uint32_t pagedNumBlocks;
/* GDN Linear-Attention */
@property (nonatomic, strong) id<MTLBuffer> gdnInQkvW;
@property (nonatomic, strong) id<MTLBuffer> gdnInQkvS;
@property (nonatomic, strong) id<MTLBuffer> gdnInZW;
@property (nonatomic, strong) id<MTLBuffer> gdnInZS;
@property (nonatomic, strong) id<MTLBuffer> gdnInAW;
@property (nonatomic, strong) id<MTLBuffer> gdnInAS;
@property (nonatomic, strong) id<MTLBuffer> gdnInBW;
@property (nonatomic, strong) id<MTLBuffer> gdnInBS;
@property (nonatomic, strong) id<MTLBuffer> gdnOutW;
@property (nonatomic, strong) id<MTLBuffer> gdnOutS;
@property (nonatomic, strong) id<MTLBuffer> gdnConv1dW;
@property (nonatomic, strong) id<MTLBuffer> gdnALog;
@property (nonatomic, strong) id<MTLBuffer> gdnDtBias;
@property (nonatomic, strong) id<MTLBuffer> gdnNormW;
@property (nonatomic, strong) id<MTLBuffer> convState;
@property (nonatomic, strong) id<MTLBuffer> ssmState;
@property (nonatomic, assign) size_t convSlotBytes;
@property (nonatomic, assign) size_t ssmSlotBytes;
@property (nonatomic, strong) id<MTLBuffer> convStateShadow;
@property (nonatomic, strong) id<MTLBuffer> ssmStateShadow;
/* Post-attention & MLP */
@property (nonatomic, strong) id<MTLBuffer> postAttnNorm;
@property (nonatomic, strong) id<MTLBuffer> gateW;
@property (nonatomic, strong) id<MTLBuffer> gateS;
@property (nonatomic, strong) id<MTLBuffer> upW;
@property (nonatomic, strong) id<MTLBuffer> upS;
@property (nonatomic, strong) id<MTLBuffer> qkvW;
@property (nonatomic, strong) id<MTLBuffer> qkvS;
@property (nonatomic, strong) id<MTLBuffer> qkvB;
@property (nonatomic, assign) uint32_t qkvFusedW4;
@property (nonatomic, assign) uint32_t qkvFused;
@property (nonatomic, assign) PrismMetalQuantSpec qkvFusedQuant;
@property (nonatomic, strong) id<MTLBuffer> gdnInAllW;
@property (nonatomic, strong) id<MTLBuffer> gdnInAllS;
@property (nonatomic, assign) uint32_t gdnFusedW4;
@property (nonatomic, assign) uint32_t gdnFused;
@property (nonatomic, assign) PrismMetalQuantSpec gdnFusedQuant;
@property (nonatomic, strong) id<MTLBuffer> gateUpW;
@property (nonatomic, strong) id<MTLBuffer> gateUpS;
@property (nonatomic, assign) uint32_t gateUpFusedW4;
@property (nonatomic, assign) uint32_t gateUpFused;
@property (nonatomic, assign) PrismMetalQuantSpec gateUpFusedQuant;
@property (nonatomic, strong) id<MTLBuffer> downW;
@property (nonatomic, strong) id<MTLBuffer> downS;
/* Gemma-4 Parallel MoE & General Sparse MoE */
@property (nonatomic, strong) id<MTLBuffer> moeRouterProjF16;
@property (nonatomic, strong) id<MTLBuffer> moeRouterBias;
@property (nonatomic, strong) id<MTLBuffer> moeRouterScale;
@property (nonatomic, strong) id<MTLBuffer> moePerExpertScale;
@property (nonatomic, strong) id<MTLBuffer> moePreNorm2;
@property (nonatomic, strong) id<MTLBuffer> moePostNorm1;
@property (nonatomic, strong) id<MTLBuffer> moePostNorm2;
@property (nonatomic, strong) id<MTLBuffer> moeGateUpW;
@property (nonatomic, strong) id<MTLBuffer> moeGateUpS;
@property (nonatomic, strong) id<MTLBuffer> moeDownW;
@property (nonatomic, strong) id<MTLBuffer> moeDownS;
@property (nonatomic, assign) uint32_t moeIsW4;
@property (nonatomic, assign) uint32_t moeDownWht;
@property (nonatomic, assign) PrismMetalQuantSpec moeGuQuant;
@property (nonatomic, assign) PrismMetalQuantSpec moeDnQuant;
@property (nonatomic, assign) uint32_t moeHasDenseMlp;
@property (nonatomic, assign) uint32_t moeExternalTiered;
@property (nonatomic, assign) uint32_t nextExtMoeLayerIdx;
@property (nonatomic, assign) uint32_t moeSplitGateUp;
@property (nonatomic, assign) uint32_t moeInterleavedGateUp;
@property (nonatomic, assign) uint32_t moeUpGgmlType;
@property (nonatomic, assign) PrismMetalQuantSpec moeUpQuant;
@property (nonatomic, strong) id<MTLBuffer> moeRouterLinearBias;
@property (nonatomic, strong) id<MTLBuffer> moeGateBias;
@property (nonatomic, strong) id<MTLBuffer> moeUpBias;
@property (nonatomic, strong) id<MTLBuffer> moeDownBias;
/* Gemma-4 E2B/E4B per-layer overrides */
@property (nonatomic, assign) uint32_t interDim;
@property (nonatomic, assign) int32_t kvSourceLayer;
@property (nonatomic, strong) id<MTLBuffer> pleGateW;
@property (nonatomic, strong) id<MTLBuffer> pleGateS;
@property (nonatomic, assign) uint32_t pleGateW4;
@property (nonatomic, strong) id<MTLBuffer> pleProjW;
@property (nonatomic, strong) id<MTLBuffer> pleProjS;
@property (nonatomic, assign) uint32_t pleProjW4;
@property (nonatomic, strong) id<MTLBuffer> plePostNorm;
/* Qwen4 Hyper-Connections, shared expert gate & per-layer Qwen4 PLE */
@property (nonatomic, strong) id<MTLBuffer> q4AttnHcNorm;
@property (nonatomic, strong) id<MTLBuffer> q4AttnHcDownF16;
@property (nonatomic, strong) id<MTLBuffer> q4AttnHcUpF16;
@property (nonatomic, strong) id<MTLBuffer> q4AttnHcInjF16;
@property (nonatomic, strong) id<MTLBuffer> q4MlpHcNorm;
@property (nonatomic, strong) id<MTLBuffer> q4MlpHcDownF16;
@property (nonatomic, strong) id<MTLBuffer> q4MlpHcUpF16;
@property (nonatomic, strong) id<MTLBuffer> q4MlpHcInjF16;
@property (nonatomic, strong) id<MTLBuffer> q4SharedGateF16;
@property (nonatomic, assign) BOOL hasQ4Ple;
@property (nonatomic, assign) uint32_t q4PleEmbedDim;
@property (nonatomic, assign) uint32_t q4PleConvKernel;
@property (nonatomic, assign) uint32_t q4PleConvDilation;
@property (nonatomic, assign) uint32_t q4PleStateLen;
@property (nonatomic, assign) size_t q4PleSlotRingBytes;
@property (nonatomic, assign) uint32_t q4PleConvCursorShadow;
@property (nonatomic, assign) BOOL q4PleNeedsResetShadow;
@property (nonatomic, assign) uint32_t q4PleNextPosShadow;
@property (nonatomic, strong) id<MTLBuffer> q4PleKeyW;
@property (nonatomic, strong) id<MTLBuffer> q4PleKeyS;
@property (nonatomic, assign) uint32_t q4PleKeyW4;
@property (nonatomic, strong) id<MTLBuffer> q4PleValW;
@property (nonatomic, strong) id<MTLBuffer> q4PleValS;
@property (nonatomic, assign) uint32_t q4PleValW4;
@property (nonatomic, strong) id<MTLBuffer> q4PleNormKey;
@property (nonatomic, strong) id<MTLBuffer> q4PleNormQuery;
@property (nonatomic, strong) id<MTLBuffer> q4PleNormConv;
@property (nonatomic, strong) id<MTLBuffer> q4PleConvW;
@property (nonatomic, strong) id<MTLBuffer> q4PleConvRing;
@property (nonatomic, strong) id<MTLBuffer> q4PleConvRingShadow;
@property (nonatomic, strong) id<MTLBuffer> q4PleEmbed;
/* QSA (Qwen4 Sparse Attention) Indexer */
@property (nonatomic, assign) BOOL hasQsa;
@property (nonatomic, assign) uint32_t qsaNHeads;
@property (nonatomic, assign) uint32_t qsaKvHeads;
@property (nonatomic, assign) uint32_t qsaHeadDim;
@property (nonatomic, assign) uint32_t qsaBudget;
@property (nonatomic, assign) uint32_t qsaCompressRatio;
@property (nonatomic, assign) float qsaEps;
@property (nonatomic, strong) id<MTLBuffer> qsaQW;
@property (nonatomic, strong) id<MTLBuffer> qsaQS;
@property (nonatomic, assign) PrismMetalQuantSpec qsaQSpec;
@property (nonatomic, strong) id<MTLBuffer> qsaKW;
@property (nonatomic, strong) id<MTLBuffer> qsaKS;
@property (nonatomic, assign) PrismMetalQuantSpec qsaKSpec;
@property (nonatomic, strong) id<MTLBuffer> qsaWeightsW;
@property (nonatomic, strong) id<MTLBuffer> qsaWeightsS;
@property (nonatomic, assign) PrismMetalQuantSpec qsaWeightsSpec;
@property (nonatomic, assign) uint32_t qsaHasWeightsProj;
@property (nonatomic, strong) id<MTLBuffer> qsaQNorm;
@property (nonatomic, assign) uint32_t qsaQNormLen;
@property (nonatomic, strong) id<MTLBuffer> qsaKNormW;
@property (nonatomic, assign) uint32_t qsaKNormWLen;
@property (nonatomic, strong) id<MTLBuffer> qsaKNormB;
@property (nonatomic, assign) uint32_t qsaKNormBLen;
@property (nonatomic, assign) uint32_t qsaCap;
@property (nonatomic, assign) uint32_t qsaBlockCap;
@property (nonatomic, strong) id<MTLBuffer> qsaTokenKeys;
@property (nonatomic, strong) id<MTLBuffer> qsaBlockKeys;
@property (nonatomic, strong) id<MTLBuffer> qsaTokenKeysShadow;
@property (nonatomic, strong) id<MTLBuffer> qsaBlockKeysShadow;
@property (nonatomic, assign) uint32_t qsaSeqLenShadow;
@property (nonatomic, assign) uint32_t qsaShadowSlot;
- (uint32_t)qsaSeqLenForSlot:(uint32_t)slot;
- (void)setQsaSeqLen:(uint32_t)len forSlot:(uint32_t)slot;
- (uint32_t)q4PleConvCursorForSlot:(uint32_t)slot;
- (void)setQ4PleConvCursor:(uint32_t)cursor forSlot:(uint32_t)slot;
- (BOOL)q4PleNeedsResetForSlot:(uint32_t)slot;
- (void)setQ4PleNeedsReset:(BOOL)needsReset forSlot:(uint32_t)slot;
- (uint32_t)q4PleNextPosForSlot:(uint32_t)slot;
- (void)setQ4PleNextPos:(uint32_t)nextPos forSlot:(uint32_t)slot;
@end

@interface PrismMetalGraphModel : NSObject
@property (nonatomic, assign) PrismMetalModelConfig cfg;
@property (nonatomic, assign) uint32_t kvSlotCount;
@property (nonatomic, assign) uint32_t activeKvSlot;
@property (nonatomic, assign) uint32_t kvDtype;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
- (void)lockModel;
- (void)unlockModel;
- (uint32_t)kvHighWaterForSlot:(uint32_t)slot;
- (void)recordKvHighWater:(uint32_t)endPos forSlot:(uint32_t)slot;
- (void)resetKvHighWaterForSlot:(uint32_t)slot;
@property (nonatomic, assign) uint32_t lmHeadIsW4;
@property (nonatomic, assign) PrismMetalQuantSpec lmHeadQuant;
@property (nonatomic, assign) uint32_t lmHeadGroupSize;
@property (nonatomic, assign) BOOL lmHeadNoWht;
@property (nonatomic, strong) id<MTLBuffer> ropeInvFreqGlobal;
@property (nonatomic, strong) id<MTLBuffer> ropeInvFreqLocal;
@property (nonatomic, strong) id<MTLBuffer> embedF16;
@property (nonatomic, strong) id<MTLBuffer> embedGgmlW;
@property (nonatomic, assign) uint32_t embedGgmlType;
@property (nonatomic, assign) BOOL embedGgmlReusesLmHead;
@property (nonatomic, strong) id<MTLBuffer> finalNorm;
@property (nonatomic, strong) id<MTLBuffer> lmHeadW;
@property (nonatomic, strong) id<MTLBuffer> lmHeadS;
@property (nonatomic, strong) id<MTLBuffer> dummyBias;
@property (nonatomic, strong) id<MTLBuffer> iqTableBuf;
@property (nonatomic, strong) NSArray<PrismMetalLayerBuffers*>* layers;
/* Scratch buffers */
@property (nonatomic, strong) id<MTLBuffer> bufX;
@property (nonatomic, strong) id<MTLBuffer> bufNorm;
@property (nonatomic, strong) id<MTLBuffer> bufNormWht;
@property (nonatomic, strong) id<MTLBuffer> bufQRaw;
@property (nonatomic, strong) id<MTLBuffer> bufQ;
@property (nonatomic, strong) id<MTLBuffer> bufAttnGate;
@property (nonatomic, strong) id<MTLBuffer> bufK;
@property (nonatomic, strong) id<MTLBuffer> bufV;
@property (nonatomic, strong) id<MTLBuffer> bufAttn;
@property (nonatomic, strong) id<MTLBuffer> bufFdPartO;
@property (nonatomic, strong) id<MTLBuffer> bufFdPartM;
@property (nonatomic, strong) id<MTLBuffer> bufFdPartL;
@property (nonatomic, strong) id<MTLBuffer> bufGdnQkv;
@property (nonatomic, strong) id<MTLBuffer> bufGdnZ;
@property (nonatomic, strong) id<MTLBuffer> bufGdnA;
@property (nonatomic, strong) id<MTLBuffer> bufGdnB;
@property (nonatomic, strong) id<MTLBuffer> bufGdnOut;
@property (nonatomic, strong) id<MTLBuffer> bufGate;
@property (nonatomic, strong) id<MTLBuffer> bufUp;
@property (nonatomic, strong) id<MTLBuffer> bufGateUp;
@property (nonatomic, strong) id<MTLBuffer> bufQkvAll;
@property (nonatomic, strong) id<MTLBuffer> bufGdnAll;
@property (nonatomic, strong) id<MTLBuffer> bufAct;
@property (nonatomic, strong) id<MTLBuffer> bufLogits;
@property (nonatomic, strong) id<MTLBuffer> bufArgmax;
@property (nonatomic, strong) id<MTLBuffer> bufArgmaxScratch;
/* Reusable GPU-side fused sampling buffers (zero hot-loop malloc once sized) */
@property (nonatomic, strong) id<MTLBuffer> bufSampleHistory;
@property (nonatomic, assign) uint32_t sampleHistoryCap;
@property (nonatomic, strong) id<MTLBuffer> bufSampleMask;
@property (nonatomic, assign) uint32_t sampleMaskWords;
@property (nonatomic, strong) id<MTLBuffer> bufSamplePartVals;
@property (nonatomic, strong) id<MTLBuffer> bufSamplePartIdx;
@property (nonatomic, strong) id<MTLBuffer> bufSampleOut;
@property (nonatomic, strong) id<MTLBuffer> bufSampleOutB;
@property (nonatomic, strong) id<MTLBuffer> bufSampleHistoryB;
@property (nonatomic, assign) uint32_t sampleHistoryCapB;
@property (nonatomic, strong) id<MTLBuffer> bufSampleMaskB;
@property (nonatomic, assign) uint32_t sampleMaskCapB;
@property (nonatomic, strong) id<MTLCommandBuffer> pendingAsyncCmd;
@property (nonatomic, assign) uint32_t pendingAsyncOutIdx;
@property (nonatomic, assign) uint32_t pendingAsyncTokenPos;
@property (nonatomic, assign) BOOL hasPendingAsync;
@property (nonatomic, strong) id<MTLBuffer> bufVerifyLogits;
@property (nonatomic, assign) size_t verifyLogitsCap;
@property (nonatomic, strong) id<MTLBuffer> bufBatchPos;
@property (nonatomic, strong) id<MTLBuffer> bufBatchSlots;
@property (nonatomic, strong) id<MTLBuffer> bufBatchSampleOut;
/* MoE scratch buffers */
@property (nonatomic, strong) id<MTLBuffer> bufMoeTopIdx;
@property (nonatomic, strong) id<MTLBuffer> bufMoeTopW;
@property (nonatomic, strong) id<MTLBuffer> bufMoeAct;
@property (nonatomic, strong) id<MTLBuffer> bufMoeOut;
@property (nonatomic, strong) id<MTLBuffer> bufMoeH1;
@property (nonatomic, strong) id<MTLBuffer> bufMoeRouterIn;
@property (nonatomic, strong) id<MTLBuffer> bufMoeRouterLogits;
@property (nonatomic, strong) id<MTLBuffer> bufMoeExpertOffsets;
@property (nonatomic, strong) id<MTLBuffer> bufMoeSortedPairs;
@property (nonatomic, strong) id<MTLBuffer> bufMoeTileInfo;
@property (nonatomic, strong) id<MTLBuffer> bufMoeIndirect;
@property (nonatomic, assign) uint32_t moeBatchCap;
/* Gemma-4 E2B/E4B PLE model-level buffers */
@property (nonatomic, strong) id<MTLBuffer> pleModelProjW;
@property (nonatomic, strong) id<MTLBuffer> pleModelProjS;
@property (nonatomic, assign) uint32_t pleModelProjW4;
@property (nonatomic, strong) id<MTLBuffer> pleProjNorm;
@property (nonatomic, strong) id<MTLBuffer> bufPleTok;
@property (nonatomic, strong) id<MTLBuffer> bufPleCtx;
@property (nonatomic, strong) id<MTLBuffer> bufPleGate;
@property (nonatomic, strong) id<MTLBuffer> bufPleAct;
@property (nonatomic, strong) id<MTLBuffer> bufPleTokBatch;
@property (nonatomic, strong) id<MTLBuffer> bufPleTokBatchB;
@property (nonatomic, strong) id<MTLBuffer> bufPleCtxBatch;
@property (nonatomic, strong) id<MTLBuffer> bufPleGateBatch;
@property (nonatomic, strong) id<MTLBuffer> bufPleActBatch;
@property (nonatomic, assign) uint32_t pleBatchCap;
@property (nonatomic, strong) id<MTLBuffer> pleTableBuf;
@property (nonatomic, assign) uint32_t pleTableNumRows;
@property (nonatomic, assign) uint32_t pleTableGgmlType;
@property (nonatomic, assign) float pleTableEmbedScale;
/* Qwen4 Hyper-Connections & PLE model-level buffers */
@property (nonatomic, strong) id<MTLBuffer> q4FinalHcNorm;
@property (nonatomic, strong) id<MTLBuffer> q4FinalHcDownF16;
@property (nonatomic, strong) id<MTLBuffer> q4FinalHcUpF16;
@property (nonatomic, strong) id<MTLBuffer> bufHcStreams;
@property (nonatomic, strong) id<MTLBuffer> bufHcNormed;
@property (nonatomic, strong) id<MTLBuffer> bufHcLow;
@property (nonatomic, strong) id<MTLBuffer> bufHcInject;
@property (nonatomic, strong) id<MTLBuffer> bufQ4SharedGate;
@property (nonatomic, assign) uint32_t q4PleEmbedDim;
@property (nonatomic, strong) id<MTLBuffer> bufQ4PleEmbed;
@property (nonatomic, strong) id<MTLBuffer> bufQ4PleKey;
@property (nonatomic, strong) id<MTLBuffer> bufQ4PleVal;
@property (nonatomic, assign) uint32_t q4PleBatchCap;
@property (nonatomic, assign) uint32_t q4PleBatchEmbedDim;
@property (nonatomic, strong) id<MTLBuffer> bufQ4PleBatchEmbed;
@property (nonatomic, strong) id<MTLBuffer> bufQ4PleBatchWht;
@property (nonatomic, strong) id<MTLBuffer> bufQ4PleBatchKey;
@property (nonatomic, strong) id<MTLBuffer> bufQ4PleBatchVal;
@property (nonatomic, assign) uint32_t q4BatchCap;
/* QSA model-level scratch buffers */
@property (nonatomic, assign) BOOL hasQsa;
@property (nonatomic, assign) uint32_t qsaBatchCap;
@property (nonatomic, assign) uint32_t qsaMaxQDim;
@property (nonatomic, assign) uint32_t qsaMaxKvDim;
@property (nonatomic, assign) uint32_t qsaMaxNHeads;
@property (nonatomic, assign) uint32_t qsaMaxBudget;
@property (nonatomic, assign) uint32_t qsaMaxCompressRatio;
@property (nonatomic, strong) id<MTLBuffer> bufQsaQ;
@property (nonatomic, strong) id<MTLBuffer> bufQsaK;
@property (nonatomic, strong) id<MTLBuffer> bufQsaW;
@property (nonatomic, strong) id<MTLBuffer> bufQsaActiveIdx;
@property (nonatomic, strong) id<MTLBuffer> bufQsaActiveCnt;
@property (nonatomic, strong) id<MTLBuffer> bufQsaBlockScores;
@property (nonatomic, strong) id<MTLBuffer> bufQsaBlockOrder;
@property (nonatomic, strong) id<MTLBuffer> bufQsaCandPos;
@property (nonatomic, strong) id<MTLBuffer> bufQsaCandScore;
@property (nonatomic, strong) id<MTLBuffer> bufQsaSelectedBits;
@property (nonatomic, assign) uint32_t qsaSelSubCap;
@property (nonatomic, assign) uint32_t qsaSelBlockCap;
@property (nonatomic, assign) uint32_t qsaSelCandCap;
@property (nonatomic, assign) uint32_t qsaSelBitWordsCap;
@property (nonatomic, assign) uint32_t qsaSelActiveCap;
@property (nonatomic, strong) id<MTLBuffer> bufRerankOut;
@property (nonatomic, assign) uint32_t rerankOutCap;
@property (nonatomic, assign) BOOL shadowCaptured;
@property (nonatomic, assign) BOOL hasExtTieredMoe;
@property (nonatomic, strong) id<MTLBuffer> extPoolBuf;
@property (nonatomic, assign) uint32_t extPoolNumSlots;
@property (nonatomic, assign) size_t extSlotGateBytes;
@property (nonatomic, assign) size_t extSlotUpBytes;
@property (nonatomic, assign) size_t extSlotDownBytes;
@property (nonatomic, assign) size_t extSlotTotalBytes;
@property (nonatomic, strong) id<MTLBuffer> bufExtDescs;
@property (nonatomic, assign) uint32_t extDescsCap;
@property (nonatomic, assign) PrismExternalMoeFetchFn extMoeFetchFn;
@property (nonatomic, assign) PrismExternalMoeReleaseFn extMoeReleaseFn;
@property (nonatomic, assign) PrismExternalMoePrefetchAsyncFn extMoePrefetchAsyncFn;
@property (nonatomic, assign) uint32_t extMoeProviderFlags;
@property (nonatomic, assign) void* extMoeUserCtx;
@property (nonatomic, assign) void* extMoeState;
@property (nonatomic, strong) id<MTLBuffer> bufLookaheadTopIdx;
@property (nonatomic, strong) id<MTLBuffer> bufLookaheadTopW;
@property (nonatomic, strong) id<MTLBuffer> bufLookaheadLogits;
@property (nonatomic, assign) BOOL encodeError;
/* Phase 2 (ABI 210): Paged KV, Varlen Batch, and Weight Repack state */
@property (nonatomic, assign) BOOL pagedKvEnabled;
@property (nonatomic, assign) uint32_t pagedKvBlockSize;
@property (nonatomic, assign) uint32_t pagedKvNumBlocks;
@property (nonatomic, assign) uint32_t phase2ActiveFlags;
@property (nonatomic, assign) uint32_t phase2MaxVarlenTokens;
@property (nonatomic, assign) uint32_t phase2MaxPagedSeqs;
@property (nonatomic, assign) BOOL weightRepackActive;
@property (nonatomic, strong) id repackState;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenPos;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenSeqIdx;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenSeqSlots;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenSeqLens;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenSeqBtOff;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenSeqNumBlks;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenSeqTokOff;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenSeqTokCnt;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenBlockTables;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenOutTokIdx;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenZeroToN;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenStepTokIdx;
@property (nonatomic, assign) uint32_t varlenTokCap;
@property (nonatomic, assign) uint32_t varlenSeqCap;
@property (nonatomic, assign) uint32_t varlenBtCap;
@property (nonatomic, assign) uint32_t varlenOutCap;
@property (nonatomic, assign) uint32_t varlenStepCap;
/* Track 2: Paged Varlen Split-K scratch & 2D Batched Argmax/Sampling scratch */
@property (nonatomic, strong) id<MTLBuffer> bufVarlenFdPartO;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenFdPartM;
@property (nonatomic, strong) id<MTLBuffer> bufVarlenFdPartL;
@property (nonatomic, assign) size_t varlenFdPartOCap;
@property (nonatomic, assign) size_t varlenFdPartMLCap;
@property (nonatomic, assign) uint32_t argmaxScratchRows;
@property (nonatomic, strong) id<MTLBuffer> bufBatchSamplePartVals;
@property (nonatomic, strong) id<MTLBuffer> bufBatchSamplePartIdx;
@property (nonatomic, strong) id<MTLBuffer> bufBatchSampleParams;
@property (nonatomic, assign) uint32_t batchSampleRowsCap;
@end

static inline void prism_metal_drain_pending_async_locked(PrismMetalGraphModel* m) {
    if (!m) return;
    if (m.pendingAsyncCmd) {
        [m.pendingAsyncCmd waitUntilCompleted];
        m.pendingAsyncCmd = nil;
    }
    m.pendingAsyncOutIdx = 0u;
    m.pendingAsyncTokenPos = 0u;
    m.hasPendingAsync = NO;
}

extern id<MTLDevice> g_dev;
extern id<MTLCommandQueue> g_queue;
extern id<MTLComputePipelineState> g_p_embed;
extern id<MTLComputePipelineState> g_p_embed_batch;
extern id<MTLComputePipelineState> g_p_rmsnorm;
extern id<MTLComputePipelineState> g_p_rmsnorm_dual;
extern id<MTLComputePipelineState> g_p_rmsnorm_add;
extern id<MTLComputePipelineState> g_p_rmsnorm_add_next_norm;
extern id<MTLComputePipelineState> g_p_gemv_w8;
extern id<MTLComputePipelineState> g_p_gemv_w4;
extern id<MTLComputePipelineState> g_p_gemm_w8_batch;
extern id<MTLComputePipelineState> g_p_gemm_w4_batch;
extern id<MTLComputePipelineState> g_p_gemm_w8_sgmm;
extern id<MTLComputePipelineState> g_p_gemm_w4_sgmm;
extern id<MTLComputePipelineState> g_p_gemv_fp8;
extern id<MTLComputePipelineState> g_p_gemm_fp8_batch;
extern id<MTLComputePipelineState> g_p_gemm_fp8_sgmm;
extern id<MTLComputePipelineState> g_p_gemv_nvfp4;
extern id<MTLComputePipelineState> g_p_gemm_nvfp4_batch;
extern id<MTLComputePipelineState> g_p_gemm_nvfp4_sgmm;
extern id<MTLComputePipelineState> g_p_gemm_w8_m4;
extern id<MTLComputePipelineState> g_p_gemm_w4_m4;
extern id<MTLComputePipelineState> g_p_gemm_fp8_m4;
extern id<MTLComputePipelineState> g_p_gemm_nvfp4_m4;
extern id<MTLComputePipelineState> g_p_gemm_ggml_m4;
extern id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_m4;
extern id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_m4;
extern id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_m4;
extern id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_m4_bm16;
extern id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_m4_bm16;
extern id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_m4_bm16;
extern int g_supports_metal4_tensor_ops;
extern id<MTLComputePipelineState> g_p_gemv_ggml;
extern id<MTLComputePipelineState> g_p_gemv_q4_k;
extern id<MTLComputePipelineState> g_p_gemv_q5_k;
extern id<MTLComputePipelineState> g_p_gemv_q6_k;
extern id<MTLComputePipelineState> g_p_gemv_q2_k;
extern id<MTLComputePipelineState> g_p_gemv_q3_k;
extern id<MTLComputePipelineState> g_p_gemv_iq4_xs;
extern id<MTLComputePipelineState> g_p_gemv_q8_0;
extern id<MTLComputePipelineState> g_p_gemv_q4_0;
extern id<MTLComputePipelineState> g_p_gemm_ggml_batch;
extern id<MTLComputePipelineState> g_p_gemm_q4_k_batch;
extern id<MTLComputePipelineState> g_p_gemm_q8_0_batch;
extern id<MTLComputePipelineState> g_p_gemm_q6_k_batch;
extern id<MTLComputePipelineState> g_p_gemm_q5_k_batch;
extern id<MTLComputePipelineState> g_p_gemm_q4_0_batch;
extern id<MTLComputePipelineState> g_p_gemm_f32_batch;
extern id<MTLComputePipelineState> g_p_gemm_ggml_sgmm;
extern id<MTLComputePipelineState> g_p_gemm_ggml_sgmm_bm8;
extern id<MTLComputePipelineState> g_p_gemm_ggml_sgmm_bm16;
extern id<MTLBuffer> g_iq_table_buf;
extern id<MTLComputePipelineState> g_p_gemv_f16;
extern id<MTLComputePipelineState> g_p_gemm_f16_batch;
extern id<MTLComputePipelineState> g_p_split_q_gate;
extern id<MTLComputePipelineState> g_p_mul_sigmoid;
extern id<MTLComputePipelineState> g_p_rope_kv;
extern id<MTLComputePipelineState> g_p_attn;
extern id<MTLComputePipelineState> g_p_fd_split;
extern id<MTLComputePipelineState> g_p_fd_reduce;
extern id<MTLComputePipelineState> g_p_flash_attn;
extern id<MTLComputePipelineState> g_p_gdn_conv;
extern id<MTLComputePipelineState> g_p_gdn_recur;
extern id<MTLComputePipelineState> g_p_gdn_recur_decode;
extern id<MTLComputePipelineState> g_p_gdn_chunk;
extern id<MTLComputePipelineState> g_p_gdn_norm;
extern id<MTLComputePipelineState> g_p_act_wht;
extern id<MTLComputePipelineState> g_p_wht;
extern id<MTLComputePipelineState> g_p_softcap;
extern id<MTLComputePipelineState> g_p_argmax;
extern id<MTLComputePipelineState> g_p_argmax_stage1;
extern id<MTLComputePipelineState> g_p_argmax_stage2;
extern id<MTLComputePipelineState> g_p_argmax_stage1_batch;
extern id<MTLComputePipelineState> g_p_argmax_stage2_batch;
extern id<MTLComputePipelineState> g_p_sample_stage1;
extern id<MTLComputePipelineState> g_p_sample_stage2;
extern id<MTLComputePipelineState> g_p_sample_stage1_batch;
extern id<MTLComputePipelineState> g_p_sample_stage2_batch;
extern id<MTLComputePipelineState> g_p_gemma4_router;
extern id<MTLComputePipelineState> g_p_gemma4_router_prep;
extern id<MTLComputePipelineState> g_p_moe_router_gemv;
extern id<MTLComputePipelineState> g_p_moe_gu_w4;
extern id<MTLComputePipelineState> g_p_moe_gu_w8;
extern id<MTLComputePipelineState> g_p_moe_dn_w4;
extern id<MTLComputePipelineState> g_p_moe_dn_w8;
extern id<MTLComputePipelineState> g_p_moe_gu_ext;
extern id<MTLComputePipelineState> g_p_moe_dn_ext;
extern id<MTLComputePipelineState> g_p_sparse_moe_router;
extern id<MTLComputePipelineState> g_p_add_f32;
extern id<MTLComputePipelineState> g_p_add_bias_rows_f32;
extern id<MTLComputePipelineState> g_p_moe_ext_gate_up_ggml;
extern id<MTLComputePipelineState> g_p_moe_ext_down_reduce_ggml;
extern id<MTLComputePipelineState> g_p_gated_shared_add;
extern id<MTLComputePipelineState> g_p_moe_combine;
extern id<MTLComputePipelineState> g_p_moe_zero_f32;
extern id<MTLComputePipelineState> g_p_gemma4_router_prep_batch;
extern id<MTLComputePipelineState> g_p_moe_router_gemm_f16;
extern id<MTLComputePipelineState> g_p_gemma4_router_batch;
extern id<MTLComputePipelineState> g_p_sparse_moe_router_batch;
extern id<MTLComputePipelineState> g_p_moe_bucket_sort;
extern id<MTLComputePipelineState> g_p_moe_gather_gu;
extern id<MTLComputePipelineState> g_p_moe_gather_dn_scatter;
extern id<MTLComputePipelineState> g_p_moe_combine_batch;
extern id<MTLComputePipelineState> g_p_gated_shared_add_batch;
extern id<MTLComputePipelineState> g_p_ple_combine;
extern id<MTLComputePipelineState> g_p_ple_table_lookup;
extern id<MTLComputePipelineState> g_p_embed_ggml;
extern id<MTLComputePipelineState> g_p_embed_batch_ggml;
extern id<MTLComputePipelineState> g_p_copy_wht;
extern id<MTLComputePipelineState> g_p_q4_embed;
extern id<MTLComputePipelineState> g_p_q4_hc_norm;
extern id<MTLComputePipelineState> g_p_q4_hc_down;
extern id<MTLComputePipelineState> g_p_q4_hc_up;
extern id<MTLComputePipelineState> g_p_q4_hc_inj;
extern id<MTLComputePipelineState> g_p_q4_hc_inj_norm;
extern id<MTLComputePipelineState> g_p_rmsnorm_gather;
extern id<MTLComputePipelineState> g_p_q4_router;
extern id<MTLComputePipelineState> g_p_q4_ple;
extern id<MTLComputePipelineState> g_p_q4_embed_batch;
extern id<MTLComputePipelineState> g_p_q4_hc_norm_batch;
extern id<MTLComputePipelineState> g_p_q4_hc_down_batch;
extern id<MTLComputePipelineState> g_p_q4_hc_up_batch;
extern id<MTLComputePipelineState> g_p_q4_hc_inj_batch;
extern id<MTLComputePipelineState> g_p_q4_hc_inj_norm_batch;
extern id<MTLComputePipelineState> g_p_q4_ple_varlen;
extern id<MTLComputePipelineState> g_p_qsa_k_append;
extern id<MTLComputePipelineState> g_p_qsa_block_mean;
extern id<MTLComputePipelineState> g_p_qsa_select;
extern id<MTLComputePipelineState> g_p_qsa_sparse_attn;
extern id<MTLComputePipelineState> g_p_qsa_k_append_varlen;
extern id<MTLComputePipelineState> g_p_qsa_block_mean_varlen;
extern id<MTLComputePipelineState> g_p_qsa_select_varlen;
extern id<MTLComputePipelineState> g_p_qsa_sparse_attn_varlen;
extern id<MTLComputePipelineState> g_p_rope_kv_multi_slot;
extern id<MTLComputePipelineState> g_p_attn_decode_multi_slot;
extern id<MTLComputePipelineState> g_p_gdn_conv_multi_slot;
extern id<MTLComputePipelineState> g_p_gdn_recur_multi_slot;
extern id<MTLComputePipelineState> g_p_rope_kv_paged_varlen;
extern id<MTLComputePipelineState> g_p_attn_paged_varlen;
extern id<MTLComputePipelineState> g_p_attn_paged_varlen_flash;
extern id<MTLComputePipelineState> g_p_attn_paged_varlen_split;
extern id<MTLComputePipelineState> g_p_attn_paged_varlen_reduce;
extern id<MTLComputePipelineState> g_p_gdn_conv_varlen_step;
extern id<MTLComputePipelineState> g_p_gdn_recur_varlen_step;
extern id<MTLComputePipelineState> g_p_gdn_conv1d_silu_varlen_seq;
extern id<MTLComputePipelineState> g_p_gdn_chunk_prefill_varlen;
extern id<MTLComputePipelineState> g_p_varlen_gather_hc_f32;
extern id<MTLComputePipelineState> g_p_gemv_q4_k_repacked;
extern id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_batch;
extern id<MTLComputePipelineState> g_p_gemv_q8_0_repacked;
extern id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_batch;
extern id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_sgmm_bm8;
extern id<MTLComputePipelineState> g_p_gemm_q4_k_repacked_sgmm_bm16;
extern id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_sgmm_bm8;
extern id<MTLComputePipelineState> g_p_gemm_q8_0_repacked_sgmm_bm16;
extern id<MTLComputePipelineState> g_p_gemv_q6_k_repacked;
extern id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_batch;
extern id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_sgmm_bm8;
extern id<MTLComputePipelineState> g_p_gemm_q6_k_repacked_sgmm_bm16;
extern int g_init_done;
extern int g_init_ok;
extern NSMutableDictionary<NSNumber*, PrismMetalGraphModel*>* g_models;
extern uint64_t g_next_model_id;
extern pthread_mutex_t g_init_mutex;
extern pthread_mutex_t g_graph_mutex;

typedef struct { uint32_t n; float eps; uint32_t wht_block; uint32_t row_stride; } C_NormParams;
typedef struct { uint32_t n; float eps; float layer_scalar; uint32_t has_norm; } C_NormAddParams;
typedef struct { uint32_t n; float eps; float layer_scalar; uint32_t has_post_norm; uint32_t next_wht_block; uint32_t write_raw; uint32_t write_wht; uint32_t _pad; } C_NormAddNextNormParams;
typedef struct { uint32_t vocab_size; uint32_t num_rows; uint32_t num_tgs; float softcap; } C_ArgmaxBatchParams;
typedef struct { uint32_t out_dim; uint32_t in_dim; uint32_t group_size; uint32_t groups_per_row; uint32_t has_bias; uint32_t add_residual; uint32_t batch_size; uint32_t quant_mode; uint32_t ggml_type; } C_GemvQuantParams;
typedef struct { uint32_t out_dim; uint32_t in_dim; } C_GemvF16Params;
typedef struct { uint32_t num_heads; uint32_t head_dim; uint32_t src_stride; } C_SplitQGateParams;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t partial_rotary_dim; uint32_t pos; float theta; float eps; uint32_t qk_norm_flags; uint32_t q_stride; uint32_t kv_stride; uint32_t use_pos_buf; uint32_t kv_cap; uint32_t sliding_window; uint32_t mrope_t; uint32_t mrope_h; uint32_t mrope_w; uint32_t mrope_s0; uint32_t mrope_s1; uint32_t use_inv_freq; uint32_t inv_freq_len; float attn_factor; uint32_t kv_dtype; uint32_t kv_slot_base; } C_RopeKvParams;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t seq_len; uint32_t max_seq; uint32_t sliding_window; float scale; float softcap; uint32_t q_stride; uint32_t kv_cap; uint32_t num_splits; uint32_t kv_dtype; uint32_t kv_slot_base; uint32_t tree_base_pos; uint32_t tree_num_tokens; uint32_t has_sinks; } C_AttnParams;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t start_pos; uint32_t batch_size; uint32_t prefix_len; uint32_t sliding_window; uint32_t q_stride; uint32_t rerank_mode; float scale; float softcap; uint32_t kv_cap; uint32_t kv_dtype; uint32_t kv_slot_base; uint32_t has_sinks; } C_FlashAttnParams;
typedef struct { uint32_t n; uint32_t wht_block; uint32_t act_kind; uint32_t interleaved_inter; float swiglu_limit; uint32_t g_stride; uint32_t u_stride; uint32_t o_stride; } C_ActWhtParams;
typedef struct { uint32_t hidden_size; uint32_t num_experts; uint32_t top_k; float eps; } C_G4RouterP;
typedef struct { uint32_t out_dim; uint32_t in_dim; uint32_t group_size; uint32_t groups_per_row; uint32_t top_k; uint32_t act_kind; uint32_t quant_mode; uint32_t ggml_type; float swiglu_limit; } C_MoeQP;
typedef struct {
    uint64_t gate_off;
    uint64_t up_off;
    uint64_t down_off;
    uint32_t gate_ggml_type;
    uint32_t up_ggml_type;
    uint32_t down_ggml_type;
    uint32_t expert_id;
    uint32_t gate_row_bytes;
    uint32_t up_row_bytes;
    uint32_t down_row_bytes;
    uint32_t pad0;
} C_MetalExtSlotDesc;
typedef struct {
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t top_k;
    uint32_t batch_size;
    uint32_t act_kind;
    uint32_t split_gate_up;
    uint32_t interleaved_gate_up;
    uint32_t has_gate_bias;
    uint32_t has_up_bias;
    uint32_t has_down_bias;
    uint32_t add_out;
    float swiglu_limit;
} C_MoeExtParams;
typedef struct { uint32_t out_dim; uint32_t in_dim; uint32_t batch_size; uint32_t _pad; } C_MoeRouterGemmP;
typedef struct { uint32_t total_pairs; uint32_t num_experts; uint32_t top_k; uint32_t tile_m; } C_MoeBucketP;
typedef struct { uint32_t out_dim; uint32_t in_dim; uint32_t group_size; uint32_t groups_per_row; uint32_t top_k; uint32_t act_kind; uint32_t quant_mode; uint32_t ggml_type; float swiglu_limit; uint32_t num_experts; uint32_t batch_size; uint32_t _pad; } C_MoeGatherP;
typedef struct { uint32_t hidden_size; uint32_t num_experts; uint32_t top_k; uint32_t has_shared_gate; uint32_t no_norm_topk; uint32_t moe_mode; uint32_t has_bias; } C_Q4RouterP;
typedef struct { uint32_t num_experts; uint32_t top_k; uint32_t moe_mode; uint32_t has_bias; uint32_t no_norm_topk; uint32_t has_expert_scale; } C_SparseRouterP;
typedef struct { uint32_t ple_dim; float proj_scale; float eps; uint32_t num_layers; } C_PleCombP;
typedef struct { uint32_t num_rows; uint32_t row_elems; uint32_t ggml_type; uint32_t batch_size; float embed_scale; uint32_t _pad; } C_PleTableLookupParams;
typedef struct { uint32_t hc_count; uint32_t hidden_size; uint32_t lowrank; float eps; uint32_t has_inject; uint32_t wht_block; uint32_t write_raw; } C_Q4HcP;
typedef struct { uint32_t hc_count; uint32_t hidden_size; uint32_t conv_kernel; uint32_t conv_dilation; uint32_t state_len; uint32_t conv_cursor; float eps; uint32_t reset_state; } C_Q4PleP;
typedef struct { uint32_t hc_count; uint32_t hidden_size; uint32_t conv_kernel; uint32_t conv_dilation; uint32_t state_len; uint32_t slot_ring_floats; float eps; uint32_t key_tok_stride; uint32_t val_tok_stride; uint32_t use_step_tok_idx; } C_Q4PleVarlenP;
typedef struct { uint32_t kv_heads; uint32_t head_dim; uint32_t compress_ratio; uint32_t start_pos; uint32_t batch_size; uint32_t tok_cap; uint32_t blk_cap; uint32_t k_norm_w_len; uint32_t k_norm_b_len; float eps; uint32_t slot_tok_base; uint32_t slot_blk_base; uint32_t do_k_norm; uint32_t has_k_bias; } C_QsaKAppendP;
typedef struct { uint32_t kv_heads; uint32_t head_dim; uint32_t compress_ratio; uint32_t first_blk; uint32_t total_seq; uint32_t slot_tok_base; uint32_t slot_blk_base; } C_QsaBlockMeanP;
typedef struct { uint32_t n_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t budget; uint32_t compress_ratio; uint32_t start_pos; uint32_t sub_off; uint32_t sub_batch; uint32_t total_qsa_seq; uint32_t sliding_window; float eps; uint32_t q_norm_len; uint32_t has_weights_proj; uint32_t slot_tok_base; uint32_t slot_blk_base; uint32_t block_stride; uint32_t cand_stride; uint32_t bit_words; uint32_t active_stride; } C_QsaSelectP;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t start_pos; uint32_t sub_off; uint32_t total_qsa_seq; uint32_t sliding_window; float scale; float softcap; uint32_t q_stride; uint32_t kv_cap; uint32_t kv_dtype; uint32_t kv_slot_base; uint32_t has_sinks; uint32_t active_stride; } C_QsaSparseAttnP;
typedef struct { uint32_t kv_heads; uint32_t head_dim; uint32_t tok_cap; uint32_t k_norm_w_len; uint32_t k_norm_b_len; float eps; uint32_t do_k_norm; uint32_t has_k_bias; } C_QsaVarlenKAppendP;
typedef struct { uint32_t kv_heads; uint32_t head_dim; uint32_t compress_ratio; uint32_t tok_cap; uint32_t blk_cap; } C_QsaVarlenBlockMeanP;
typedef struct { uint32_t n_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t budget; uint32_t compress_ratio; uint32_t sub_off; uint32_t sub_batch; uint32_t sliding_window; float eps; uint32_t q_norm_len; uint32_t has_weights_proj; uint32_t tok_cap; uint32_t blk_cap; uint32_t block_stride; uint32_t cand_stride; uint32_t bit_words; uint32_t active_stride; } C_QsaVarlenSelectP;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t sub_off; uint32_t sliding_window; float scale; float softcap; uint32_t q_stride; uint32_t kv_cap; uint32_t kv_dtype; uint32_t has_sinks; uint32_t active_stride; uint32_t use_paged_kv; uint32_t block_size; uint32_t blk_shift; uint32_t blk_mask; uint32_t num_physical_blocks; } C_QsaVarlenSparseAttnP;
typedef struct { uint32_t conv_dim; uint32_t conv_kernel; uint32_t reset_state; uint32_t batch_size; uint32_t row_stride; } C_GdnConvParams;
typedef struct { uint32_t num_k_heads; uint32_t k_head_dim; uint32_t num_v_heads; uint32_t v_head_dim; uint32_t key_dim; uint32_t reset_state; uint32_t batch_size; uint32_t qkv_stride; uint32_t ab_stride; } C_GdnRecurParams;
typedef struct { uint32_t num_v_heads; uint32_t v_head_dim; float eps; uint32_t wht_block; uint32_t z_stride; uint32_t gate_sigmoid; } C_GdnNormParams;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t partial_rotary_dim; float theta; float eps; uint32_t qk_norm_flags; uint32_t q_stride; uint32_t kv_stride; uint32_t kv_cap; uint32_t sliding_window; uint32_t use_inv_freq; uint32_t inv_freq_len; float attn_factor; uint32_t kv_dtype; uint32_t is_kv_shared; } C_BatchRopeKvParams;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t sliding_window; float scale; float softcap; uint32_t q_stride; uint32_t kv_cap; uint32_t kv_dtype; uint32_t has_sinks; } C_BatchAttnParams;
typedef struct { uint32_t conv_dim; uint32_t conv_kernel; uint32_t row_stride; uint32_t conv_slot_floats; } C_BatchGdnConvParams;
typedef struct { uint32_t num_k_heads; uint32_t k_head_dim; uint32_t num_v_heads; uint32_t v_head_dim; uint32_t key_dim; uint32_t tiled_kh; uint32_t qkv_stride; uint32_t ab_stride; uint64_t ssm_slot_floats; } C_BatchGdnRecurParams;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t partial_rotary_dim; float theta; float eps; uint32_t qk_norm_flags; uint32_t q_stride; uint32_t kv_stride; uint32_t use_paged_kv; uint32_t block_size; uint32_t blk_shift; uint32_t blk_mask; uint32_t num_physical_blocks; uint32_t kv_cap; uint32_t sliding_window; uint32_t use_inv_freq; uint32_t inv_freq_len; float attn_factor; uint32_t kv_dtype; uint32_t is_kv_shared; uint32_t _pad; } C_PagedRopeKvParams;
typedef struct { uint32_t q_heads; uint32_t kv_heads; uint32_t head_dim; uint32_t use_paged_kv; uint32_t block_size; uint32_t blk_shift; uint32_t blk_mask; uint32_t num_physical_blocks; uint32_t sliding_window; float scale; float softcap; uint32_t q_stride; uint32_t kv_cap; uint32_t kv_dtype; uint32_t has_sinks; uint32_t num_splits; } C_PagedAttnParams;

#define PRISM_METAL_SAMPLE_NUM_TGS 64u
#define PRISM_METAL_SAMPLE_TG_SIZE 256u
#define PRISM_METAL_SAMPLE_MAX_TOPK 64u
#define PRISM_METAL_SAMPLE_PART_VALS_LEN (PRISM_METAL_SAMPLE_NUM_TGS * (PRISM_METAL_SAMPLE_MAX_TOPK + 1u))
#define PRISM_METAL_SAMPLE_PART_IDX_LEN (PRISM_METAL_SAMPLE_NUM_TGS * PRISM_METAL_SAMPLE_MAX_TOPK)
#define PRISM_METAL_SAMPLE_OUT_WORDS 2u

typedef struct {
    uint64_t rng_seed;
    uint32_t vocab_size;
    float temperature;
    float top_p;
    float min_p;
    uint32_t top_k;
    float repetition_penalty;
    float frequency_penalty;
    uint32_t history_len;
    uint32_t vocab_bitmask_words;
    uint32_t _pad;
} C_SampleParams;

typedef struct {
    uint64_t rng_seed;
    uint32_t vocab_size;
    float temperature;
    float top_p;
    float min_p;
    uint32_t top_k;
    float repetition_penalty;
    float frequency_penalty;
    uint32_t history_len;
    uint32_t vocab_bitmask_words;
    uint32_t history_off;
    uint32_t mask_off;
    float softcap;
    uint32_t _pad0;
    uint32_t _pad1;
} C_BatchSampleRowParams;

static inline uint32_t adaptive_wht_block(uint32_t in_dim, uint32_t max_block) {
    if (max_block <= 1u || in_dim == 0u) return 1u;
    if ((in_dim % max_block) == 0u) return max_block;
    uint32_t b = 1u;
    if (max_block >= 128u) b = 128u;
    else if (max_block >= 64u) b = 64u;
    else if (max_block >= 32u) b = 32u;
    while (b >= 32u) {
        if ((in_dim % b) == 0u) return b;
        b >>= 1;
    }
    return 1u;
}

int prism_metal_ensure_kv_capacity(PrismMetalGraphModel* m, uint32_t required_len);
int prism_metal_ensure_kv_capacity_ex(PrismMetalGraphModel* m, uint32_t required_len, int include_swa);
PrismMetalGraphModel* prism_metal_lookup_model(uint64_t model_handle);
int prism_metal_ensure_qwen4_batch_buffers_locked(PrismMetalGraphModel* m, uint32_t batch_size);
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
);

static inline uint32_t prism_q4_ple_total_embed_dim(PrismMetalGraphModel* m) {
    uint32_t total = 0u;
    for (PrismMetalLayerBuffers* lb in m.layers) {
        if (lb.hasQ4Ple && lb.q4PleKeyW && lb.q4PleValW) {
            total += lb.q4PleEmbedDim;
        }
    }
    return total;
}

static inline int prism_ensure_q4_ple_batch_buffers_locked(
    PrismMetalGraphModel* m,
    uint32_t batch_size,
    uint32_t max_pe
) {
    if (batch_size == 0u || max_pe == 0u) return 0;
    size_t align_pad_elems = 4u * (size_t)m.cfg.num_layers;
    size_t need_emb_bytes = ((size_t)batch_size * (size_t)max_pe + align_pad_elems) * sizeof(float);
    if (m.q4PleBatchCap >= batch_size && m.q4PleBatchEmbedDim >= max_pe &&
        m.bufQ4PleBatchEmbed && [m.bufQ4PleBatchEmbed length] >= need_emb_bytes &&
        m.bufQ4PleBatchWht && m.bufQ4PleBatchKey && m.bufQ4PleBatchVal) {
        return 1;
    }
    uint32_t cap = (batch_size > m.q4PleBatchCap) ? batch_size : m.q4PleBatchCap;
    if (cap < 64u) cap = 64u;
    uint32_t pe_cap = (max_pe > m.q4PleBatchEmbedDim) ? max_pe : m.q4PleBatchEmbedDim;
    uint32_t h = m.cfg.hidden_size;
    uint32_t hc = m.cfg.qwen4_hc_count;
    size_t alloc_emb_bytes = ((size_t)cap * (size_t)pe_cap + align_pad_elems) * sizeof(float);
    id<MTLBuffer> b_emb = [g_dev newBufferWithLength:alloc_emb_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_wht = [g_dev newBufferWithLength:(size_t)cap * (size_t)pe_cap * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_key = [g_dev newBufferWithLength:(size_t)cap * (size_t)hc * (size_t)h * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_val = [g_dev newBufferWithLength:(size_t)cap * (size_t)h * sizeof(float) options:MTLResourceStorageModeShared];
    if (!b_emb || !b_wht || !b_key || !b_val) {
        return 0;
    }
    m.bufQ4PleBatchEmbed = b_emb;
    m.bufQ4PleBatchWht = b_wht;
    m.bufQ4PleBatchKey = b_key;
    m.bufQ4PleBatchVal = b_val;
    m.q4PleBatchCap = cap;
    m.q4PleBatchEmbedDim = pe_cap;
    return 1;
}

static inline void prism_encode_copy_wht_batch_off(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src_buf,
    NSUInteger src_off,
    id<MTLBuffer> dst_buf,
    NSUInteger dst_off,
    uint32_t dim,
    uint32_t batch_size,
    uint32_t max_wht
) {
    uint32_t blk = adaptive_wht_block(dim, max_wht);
    uint32_t total_n = batch_size * dim;
    [enc setComputePipelineState:g_p_copy_wht];
    [enc setBuffer:src_buf offset:src_off atIndex:0];
    [enc setBuffer:dst_buf offset:dst_off atIndex:1];
    [enc setBytes:&total_n length:sizeof(total_n) atIndex:2];
    [enc setBytes:&blk length:sizeof(blk) atIndex:3];
    if (blk > 1u && (total_n % blk) == 0u) {
        uint32_t tg = (blk == 128u) ? 32u : ((blk >= 64u) ? 64u : 32u);
        [enc dispatchThreadgroups:MTLSizeMake(total_n / blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((total_n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

#endif /* PRISM_HAL_METAL_COMMON_H */
