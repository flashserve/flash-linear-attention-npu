// 定义 Host 向 kernel 传递的 tiling 数据以及用于校验 UB 容量的缓冲区大小。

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
// 向量 Cast 的 BF16 输入至少占用一个对齐块。
constexpr uint32_t CastGuardBytes = CopyBlockBytes;
constexpr uint32_t ScratchBytes = 8 * KeyDim * sizeof(float);

// 计算系数槽大小，计入 Cast 保护区以及 A2/A3 的 bank 偏移和对齐。
constexpr uint32_t CoefficientSlotBytes(uint32_t tokens, bool a5)
{
    const uint32_t payload = tokens * KeyDim * sizeof(float) + CastGuardBytes;
    if (a5) {
        return payload;
    }
    // 使 A2 系数起始地址与状态块基址错开半个 bank 组周期。
    return (payload + A2CoefficientOffset + A2BankGroupPeriod - 1) / A2BankGroupPeriod * A2BankGroupPeriod;
}

// 计算带填充的 FP32 状态块大小，必要时另计紧凑 BF16 输入区。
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

// 计算输入和工作状态双缓冲、快照、卷积暂存区及 A2/A3 临时区的 UB 用量。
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
    return inputBytes + 2 * liveBytes + snapshotBytes + (a5 ? 0 : ScratchBytes) + ConvUbBytes;
}
constexpr int32_t NoBoundary = -1;

// 同一动态输入列表的各层共用一组以元素计的步长。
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
    uint32_t streamStates;
    uint32_t canBypassStateL2;
};

// 只计算整批共享的 A5 策略，具体请求的快照目标和地址由 kernel 确认。
inline void ConfigureA5StateIo(CommitTiling &tiling, bool bf16)
{
    const bool shortWindow = tiling.cacheTokens <= A5TokenTile;
    tiling.streamStates = shortWindow && tiling.layers >= tiling.groups && tiling.workCount > tiling.groups;
    tiling.canBypassStateL2 = !bf16 && shortWindow && tiling.stride.state[RowAxis] == KeyDim;
}

struct CommitCompileInfo {
};
} // 命名空间 KdaRecoverssm
