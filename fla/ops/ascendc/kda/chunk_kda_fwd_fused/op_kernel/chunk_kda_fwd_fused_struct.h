/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef CHUNK_KDA_FWD_FUSED_STRUCT_H
#define CHUNK_KDA_FWD_FUSED_STRUCT_H

#include <cstdint>

struct KdaFd32TilingData {
    uint64_t nChunks;
    uint64_t scaleBf16;
    uint64_t gateScaleBits;
    uint64_t headNum;
    uint64_t seqLen;
    uint64_t hasInitialState;
    uint64_t outputFinalState;
    uint64_t qkGroup;
    uint64_t taskCount;
    uint64_t hvNumReal;
    uint64_t blockNum;
    uint64_t varlenMode;
    uint64_t outTokenMajor;
    uint64_t epsilonBits;
    uint64_t gateFlags;
    uint64_t exportSavedValues;
};

#endif // CHUNK_KDA_FWD_FUSED_STRUCT_H
