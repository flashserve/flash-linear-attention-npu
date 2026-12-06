#pragma once

#include <stdint.h>

namespace KdaRecoverssm
{
constexpr uint32_t StateBf16Mask = 1U << 0;
constexpr uint32_t CorrectionBf16Mask = 1U << 1;
constexpr uint32_t KgBf16Mask = 1U << 2;
constexpr uint32_t ConvBf16Mask = 1U << 3;
constexpr uint32_t CopyBlockBytes = 32;
constexpr uint32_t FloatsPerCopyBlock = CopyBlockBytes / sizeof(float);
constexpr uint32_t ConvTileBytes = 256;
constexpr uint32_t StateCastRows = 8;
constexpr uint32_t KeyDim = 128;
constexpr uint32_t ValueDim = 128;
constexpr uint32_t A2A3Rows = 64;
constexpr uint32_t A5Rows = 128;
constexpr uint32_t A2A3TokenTile = 16;
constexpr uint32_t A5TokenTile = 8;
constexpr uint32_t ConvUbBytes = 4096;
constexpr uint32_t UbGuard = 2048;
constexpr uint32_t StrideTileBytes = 1024;
constexpr uint32_t ScratchBytes = 8 * KeyDim * sizeof(float);

constexpr uint32_t CommitUbBytes(uint32_t rows, uint32_t tokens)
{
    const uint32_t replayInputs = 2 * tokens * (2 * KeyDim + rows);
    const uint32_t stateSlots = 3 * rows * KeyDim;
    return (replayInputs + stateSlots) * sizeof(float) + ScratchBytes + ConvUbBytes + StrideTileBytes;
}

constexpr bool HasCommitUb(uint64_t available, bool a5)
{
    return available >= (a5 ? CommitUbBytes(A5Rows, A5TokenTile) : CommitUbBytes(A2A3Rows, A2A3TokenTile)) + UbGuard;
}
constexpr int32_t NoBoundary = -1;

struct CommitTiling {
    uint64_t layers;
    uint64_t blocks;
    uint64_t heads;
    uint64_t requests;
    uint64_t workCount;
    uint64_t groups;
    uint64_t kgBlockStride;
    uint64_t stateHeadStride;
    uint64_t stateVStride;
    uint64_t stateKStride;
    uint64_t stateBlockStride;
    uint64_t correctionHeadStride;
    uint64_t correctionTokenStride;
    uint64_t correctionVStride;
    uint64_t kgHeadStride;
    uint64_t kgTokenStride;
    uint32_t channels;
    uint32_t history;
    uint32_t cacheTokens;
    uint32_t rowsPerAiv;
    uint32_t tokensPerSlot;
    uint32_t convLayout; // 0: [P,C,W], 1: [P,W,C]
    uint32_t stateBf16;
    uint32_t correctionBf16;
    uint32_t kgBf16;
    uint32_t convBf16;
    uint32_t stateFields;
    uint32_t correctionFields;
    uint64_t tablePitch[7];
    uint64_t stateFieldPitch;
    uint64_t correctionFieldPitch;
    uint64_t requestPitch[5];
    uint64_t keyPitch[5];
    uint64_t gatePitch[5];
    uint64_t valueHeadsPerKeyHead;
};

struct CommitCompileInfo {
};
} // namespace KdaRecoverssm
