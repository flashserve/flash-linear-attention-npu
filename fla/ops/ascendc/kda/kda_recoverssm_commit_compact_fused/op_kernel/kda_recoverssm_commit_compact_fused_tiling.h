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
constexpr uint32_t A5Rows = 64;
constexpr uint32_t A2A3TokenTile = 8;
constexpr uint32_t A5TokenTile = 8;
constexpr uint32_t StateRowBytes = KeyDim * sizeof(float) + CopyBlockBytes;
constexpr uint32_t StateRowFloats = StateRowBytes / sizeof(float);
constexpr uint32_t StateRowBlocks = StateRowBytes / CopyBlockBytes;
constexpr uint32_t A5StateRowBytes = KeyDim * sizeof(float);
constexpr uint32_t A5StateRowFloats = A5StateRowBytes / sizeof(float);
constexpr uint32_t PackedStateRowBytes = KeyDim * sizeof(uint16_t);
constexpr uint32_t A2BankGroups = 16;
constexpr uint32_t A2BankGroupPeriod = A2BankGroups * CopyBlockBytes;
constexpr uint32_t A2CoefficientOffset = A2BankGroupPeriod / 2;
constexpr uint32_t ConvUbBytes = 4096;
constexpr uint32_t A2Fp32ConvUbBytes = 16384;
constexpr uint32_t A2Bf16ConvUbBytes = 22528;
constexpr uint32_t A2ConvUbBytes = A2Fp32ConvUbBytes;
constexpr uint32_t A5Fp32ConvUbBytes = 28672;
constexpr uint32_t A5Bf16ConvUbBytes = 57344;
constexpr uint32_t A5ConvUbBytes = A5Fp32ConvUbBytes;
constexpr uint32_t UbGuard = 2048;
// 向量 Cast 的 BF16 输入至少占用一个对齐块。
constexpr uint32_t CastGuardBytes = CopyBlockBytes;
// 为 A2/A3 左右半行错开 bank 组的 ping-pong Brcb 缓冲区保留 2240 个 FP32 元素（8960 B）。
constexpr uint32_t ScratchBytes = 2240 * sizeof(float);

// 计算系数槽大小；A5 在单次 VF 内直接读取紧凑 BF16 并 Cast，A2 保留 FP32 展开区及 bank 错位对齐。
constexpr uint32_t CoefficientSlotBytes(uint32_t tokens, bool a5)
{
    if (a5) {
        return tokens * KeyDim * sizeof(uint16_t);
    }
    const uint32_t payload = tokens * KeyDim * sizeof(float) + CastGuardBytes;
    // 使 A2 系数起始地址与状态块基址错开半个 bank 组周期。
    return (payload + A2CoefficientOffset + A2BankGroupPeriod - 1) / A2BankGroupPeriod * A2BankGroupPeriod;
}

// 计算带填充的 FP32 状态块大小，必要时另计紧凑 BF16 输入区。
constexpr uint32_t LiveStateSlotBytes(uint32_t rows, bool needsPackedInput)
{
    return rows * (StateRowBytes + (needsPackedInput ? PackedStateRowBytes : 0));
}

constexpr uint32_t A2CoefficientSlotBytes = CoefficientSlotBytes(A2A3TokenTile, false);
constexpr uint32_t A2CoefficientPairBytes =
    ((A2CoefficientOffset + 2U * A2A3TokenTile * KeyDim * (sizeof(float) + sizeof(uint16_t)) +
      A2BankGroupPeriod - 1U) / A2BankGroupPeriod) * A2BankGroupPeriod;
constexpr uint32_t A5CoefficientSlotBytes = CoefficientSlotBytes(A5TokenTile, true);
constexpr uint32_t A2LiveSlotBytes = LiveStateSlotBytes(A2A3Rows, false);
constexpr uint32_t A5LiveSlotBytes = A5Rows * A5StateRowBytes;
constexpr uint32_t A5PackedStateSlotBytes = A5Rows * PackedStateRowBytes;
constexpr uint32_t A5StateSlots = 2;
constexpr uint32_t A5FinalSlots = 2;
constexpr uint32_t A5InputSlots = 2;
constexpr uint32_t A5BndSlots = 2;
constexpr uint32_t A5Fp32BndSlots = A5BndSlots;

// 计算输入和工作状态双缓冲、终态输出双缓冲、快照、卷积暂存区及 A2/A3 临时区的 UB 用量。
constexpr uint32_t CommitUbBytes(bool a5, bool bf16, uint64_t slots)
{
    (void)slots;
    const uint32_t rows = A2A3Rows;
    const uint32_t tokens = a5 ? A5TokenTile : A2A3TokenTile;
    const uint32_t pairBytes = a5 ? (2U * A5CoefficientSlotBytes) : A2CoefficientPairBytes;
    const uint32_t numInputSlots = a5 ? A5InputSlots : 2U;
    const uint32_t inputBytes = numInputSlots * (pairBytes + tokens * rows * sizeof(float));
    // A5 2-AIV (64 行/AIV, 512B 无填充行): 2 输入状态槽 + 2 终态输出槽 + 2 输入系数槽 + 2 boundary 槽 + 28 KiB (FP32) / 56 KiB (BF16) Conv。
    // A2 2-AIV (64 行/AIV, T=8, 分模式压满 189.75 / 192 KiB UB):
    //   FP32: 2 输入/边界槽 (state0/1) + 2 独立终态槽 (final0/1) + 16 KiB Conv = 189.75 KiB；
    //   BF16: 1 FP32 工作槽 (live_) + 2 packed 输入槽 + 2 packed 终态槽 + 2 packed 边界槽 + 22 KiB Conv = 189.75 KiB。
    const uint32_t numStateSlots = a5 ? A5StateSlots : (bf16 ? 1U : 2U);
    const uint32_t snapshotBytes = a5
        ? (A5BndSlots * rows * A5StateRowBytes)
        : (bf16 ? 2 * rows * PackedStateRowBytes : 0U);
    const uint32_t bndPackedBytes = (!a5 && bf16) ? 2 * rows * PackedStateRowBytes : 0U;
    const uint32_t a5LiveBytes = bf16 ? A5PackedStateSlotBytes : A5LiveSlotBytes;
    const uint32_t liveBytes = a5 ? a5LiveBytes : A2LiveSlotBytes;
    const uint32_t a2FinalBytes = 2U * (bf16 ? (rows * PackedStateRowBytes) : A2LiveSlotBytes);
    const uint32_t finalBytes = a5 ? (A5FinalSlots * a5LiveBytes) : a2FinalBytes;
    const uint32_t convBytes =
        a5 ? (bf16 ? A5Bf16ConvUbBytes : A5Fp32ConvUbBytes) : (bf16 ? A2Bf16ConvUbBytes : A2Fp32ConvUbBytes);
    return inputBytes + numStateSlots * liveBytes + finalBytes + snapshotBytes + bndPackedBytes +
           (a5 ? 0 : ScratchBytes) + convBytes;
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

// 当估算总 State 搬运量（读+写）超过 L2 容量一半时关闭 State 的 L2 缓存，避免大工作集写分配与脏行驱逐；
// 小工作集保留 L2 缓存以利用 L2 命中与写回缓冲。
inline bool ShouldBypassStateL2(const CommitTiling &tiling, bool bf16, uint64_t l2Bytes)
{
    const uint64_t l2Threshold = l2Bytes / 2ULL;
    const uint64_t perHeadTraffic =
        static_cast<uint64_t>(ValueDim) * KeyDim * (bf16 ? sizeof(uint16_t) : sizeof(float)) *
        (tiling.alignMode ? 3ULL : 2ULL);
    if (l2Threshold >= perHeadTraffic) {
        const uint64_t maxWorkHeads = l2Threshold / perHeadTraffic;
        if (tiling.heads <= maxWorkHeads / tiling.workCount) {
            return false;
        }
    }
    return true;
}

// 只计算整批共享的 A5 策略，具体请求的快照目标和地址由 kernel 确认。
inline void ConfigureA5StateIo(CommitTiling &tiling, bool bf16, uint64_t l2Bytes = 0)
{
    const bool shortWindow = tiling.cacheTokens <= A5TokenTile;
    tiling.streamStates = shortWindow && tiling.layers >= tiling.groups && tiling.workCount > tiling.groups;
    tiling.canBypassStateL2 = ShouldBypassStateL2(tiling, bf16, l2Bytes) ? 1U : 0U;
}

struct CommitCompileInfo {
};
} // 命名空间 KdaRecoverssm
