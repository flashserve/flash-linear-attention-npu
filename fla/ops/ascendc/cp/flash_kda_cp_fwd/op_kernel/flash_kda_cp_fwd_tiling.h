// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once
#include <cstdint>

constexpr uint64_t kChunkRecurrenceWorkerBytes = 802 * 1024;

struct FlashKdaCpFwdTiling {
    uint32_t tokens;
    uint32_t ranks;
    uint32_t segments;
    uint32_t heads;
    uint32_t workers;
    uint32_t controlWorker;
    uint32_t epoch;
    uint32_t gateFlags;
    uint32_t hasBias;
    uint32_t saveFinal;
    uint32_t useInputStrides;
    uint32_t preNumRanks;
    uint32_t postNumRanks;
    uint32_t exchangeMode;
    float queryScale;
    float lowerBound;
    uint32_t saveTraining;
    uint32_t disableRecompute;
    uint32_t savedChunks;
    uint32_t stateVFirst;
    uint32_t relativeScores;
    uint32_t useGateInKernel;
    uint32_t useQkL2Norm;
    uint32_t useBetaSigmoid;
    uint32_t hasAlpha;
    uint32_t wholeWorldSequence;  // occupies the previous alignment padding
    uint64_t inputStrides[5][3];
    uint64_t systemWorkspace;
};
