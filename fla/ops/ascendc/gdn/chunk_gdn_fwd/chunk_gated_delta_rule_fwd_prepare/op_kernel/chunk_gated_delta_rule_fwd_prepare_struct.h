/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_PREPARE_STRUCT_H
#define CHUNK_GATED_DELTA_RULE_FWD_PREPARE_STRUCT_H

#include <cstdint>

struct ChunkGatedDeltaRuleFwdStageTilingData {
    int64_t inputBatchSize;
    int64_t queryKeyHeadCount;
    int64_t valueHeadCount;
    int64_t sequenceTokenLength;
    int64_t queryKeyHeadDim;
    int64_t valueHeadDim;
    int64_t valueHeadsPerQueryKeyHead;
    int64_t tokensPerChunk;
    int64_t packedSequenceCount;
    int64_t isVariableLengthPacked;
    int64_t hasChunkIndexTable;
    int64_t enableQueryKeyL2NormInKernel;
    int64_t enableFusedGateSoftplus;
    int64_t enableBetaSigmoid;
    int64_t hasGateDtBias;
    int64_t hasQueryHatGmOutput;
    int64_t hasKeyHatGmOutput;
    int64_t scaleBetaByTwoWhenNegEigval;
    int64_t useExp2ForGateCumsum;
    int64_t queryKeyStorageDtype;
    int64_t gateStorageDtype;
    int64_t betaStorageDtype;
    int64_t totalChunkTileCount;
    int64_t hasAOutput;
};

#endif // CHUNK_GATED_DELTA_RULE_FWD_PREPARE_STRUCT_H
