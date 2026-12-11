#pragma once

#include <stdint.h>

namespace KdaRecoverssm
{
constexpr uint32_t StateBf16Mask = 1U << 0;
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
constexpr uint32_t StateRowBytes = KeyDim * sizeof(float) + CopyBlockBytes;
constexpr uint32_t StateRowFloats = StateRowBytes / sizeof(float);
constexpr uint32_t StateRowBlocks = StateRowBytes / CopyBlockBytes;
constexpr uint32_t PackedStateRowBytes = KeyDim * sizeof(uint16_t);
constexpr uint32_t A2BankGroups = 16;
constexpr uint32_t A2BankGroupPeriod = A2BankGroups * CopyBlockBytes;
constexpr uint32_t A2CoefficientOffset = A2BankGroupPeriod / 2;
constexpr uint32_t ConvUbBytes = 4096;
constexpr uint32_t UbGuard = 2048;
// A vector cast consumes at least one aligned BF16 input block.
constexpr uint32_t CastGuardBytes = CopyBlockBytes;
constexpr uint32_t StrideTileBytes = 1024;
constexpr uint32_t StrideTileElements = StrideTileBytes / CopyBlockBytes;
constexpr uint32_t StrideWorkspaceBytes = StrideTileElements * sizeof(float);
constexpr uint32_t ScratchBytes = 8 * KeyDim * sizeof(float);

constexpr uint32_t CoefficientSlotBytes(uint32_t tokens, bool a5)
{
    const uint32_t payload = tokens * KeyDim * sizeof(float) + CastGuardBytes;
    if (a5) {
        return payload;
    }
    // Start each A2 coefficient half a group period from the state tile base.
    return (payload + A2CoefficientOffset + A2BankGroupPeriod - 1) / A2BankGroupPeriod * A2BankGroupPeriod;
}

constexpr uint32_t LiveStateSlotBytes(uint32_t rows, bool needsPackedInput)
{
    return rows * (StateRowBytes + (needsPackedInput ? PackedStateRowBytes : 0));
}

constexpr uint32_t A2CoefficientSlotBytes = CoefficientSlotBytes(A2A3TokenTile, false);
constexpr uint32_t A5CoefficientSlotBytes = CoefficientSlotBytes(A5TokenTile, true);
constexpr uint32_t A2LiveSlotBytes = LiveStateSlotBytes(A2A3Rows, false);
constexpr uint32_t A2LiveSlotWithPackedInputBytes = LiveStateSlotBytes(A2A3Rows, true);
constexpr uint32_t A5LiveSlotBytes = LiveStateSlotBytes(A5Rows, false);
constexpr uint32_t A5PackedStateSlotBytes = 2 * A5Rows * PackedStateRowBytes;

constexpr uint32_t CommitUbBytes(bool a5, bool bf16, uint64_t slots)
{
    const uint32_t rows = a5 ? A5Rows : A2A3Rows;
    const uint32_t tokens = a5 ? A5TokenTile : A2A3TokenTile;
    const uint32_t coefficientBytes = a5 ? A5CoefficientSlotBytes : A2CoefficientSlotBytes;
    const uint32_t inputBytes = 4 * coefficientBytes + 2 * tokens * rows * sizeof(float);
    const uint32_t snapshotBytes = rows * StateRowBytes + (a5 ? CopyBlockBytes : 0);
    const uint32_t a2LiveBytes = bf16 && slots > A2A3TokenTile ? A2LiveSlotWithPackedInputBytes : A2LiveSlotBytes;
    const uint32_t a5LiveBytes = bf16 ? A5PackedStateSlotBytes : A5LiveSlotBytes;
    const uint32_t liveBytes = a5 ? a5LiveBytes : a2LiveBytes;
    return inputBytes + 2 * liveBytes + snapshotBytes + (a5 ? 0 : ScratchBytes) + ConvUbBytes + StrideTileBytes;
}
constexpr int32_t NoBoundary = -1;

// One element-stride tuple per homogeneous dynamic input list.
enum PageAxis : uint32_t { OuterAxis, HeadAxis, RowAxis, ColumnAxis, PageRank };
enum ConvAxis : uint32_t { BlockAxis, ChannelAxis, TokenAxis, ConvRank };
struct PageStrides {
    uint64_t state[PageRank];
    uint64_t correction[PageRank];
    uint64_t conv[ConvRank];
    uint64_t key[PageRank];
    uint64_t decay[PageRank];
};
constexpr uint64_t WorkspaceLimit = 200ULL * 1024 * 1024;
constexpr uint32_t PlanVectors = 7;
struct CommitTiling {
    PageStrides stride;
    uint64_t layers, blocks, heads, requests, workCount, groups, valueHeadsPerKeyHead;
    uint64_t requestPitch[PlanVectors];
    int64_t nullBlockId;
    uint32_t channels, history, cacheTokens, rowsPerAiv, tokensPerSlot;
    uint32_t alignMode;
};

struct CommitCompileInfo {
};
} // namespace KdaRecoverssm
