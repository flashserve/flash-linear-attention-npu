#pragma once
#include "kernel_operator.h"
namespace Gdn2Forward {
struct ChunkGdn2FwdTilingData {
    uint32_t batch;
    uint32_t seqNum;
    uint32_t seqLen;
    uint32_t qkHeadNum;
    uint32_t valueHeadNum;
    uint32_t headDim;
    uint32_t totalChunks;
    uint32_t usedCoreNum;
    uint32_t headsPerPartition;
    uint32_t stopStage;
    float epsilon;
    float lowerBound;
    float scale;
    bool isVarLen;
    bool inputSequenceMajor;
    bool hasDtBias;
    bool hasInitialState;
    uint64_t fwdHBase;
    uint64_t vWork;
    uint64_t vUpdate;
    uint64_t kDecay;
    uint64_t hWork;
    uint64_t numSeq;
    uint64_t numChunks;
    uint64_t outputScratch;
    uint64_t userBytes;
    uint32_t valueDim;
    uint32_t outputMask;
    uint32_t gateMode;
    bool normalizeQk;
    bool useExp2;
    bool hasALog;
    uint64_t coreBoundCount;
    int64_t coreTaskBounds[32];

};

}
