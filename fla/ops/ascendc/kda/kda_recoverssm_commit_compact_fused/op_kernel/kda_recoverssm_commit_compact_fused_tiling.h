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
    uint64_t layers; // 层数 D，每层各有一组状态池和缓存。
    uint64_t blocks; // 每层状态池的块数 P，请求中的块索引以 P 为上界。
    uint64_t heads; // 状态和 correction 的 value head 数 HV。
    uint64_t requests; // 批内请求数 B，也是每个请求向量的长度。
    uint64_t workCount; // 层与请求的组合总数 D × B，包含提交长度为零的请求。
    uint64_t groups; // 并行工作组数；A2/A3 每组两个 AIV 分摊 V 行，A5 每组一个 AIV。
    uint64_t kgBlockStride; // K/G 的块步长预留字段；host 填 0，当前寻址使用 keyPitch 和 gatePitch。
    uint64_t stateHeadStride; // initial_state_ref 的 HV 轴元素步长，供单列状态地址表使用。
    uint64_t stateVStride; // initial_state_ref 的 V 轴元素步长，供单列状态地址表使用。
    uint64_t stateKStride; // initial_state_ref 的 K 轴元素步长，供单列状态地址表使用。
    uint64_t stateBlockStride; // initial_state_ref 的块轴 P 的元素步长，供单列状态地址表使用。
    uint64_t correctionHeadStride; // correction_ref 的 HV 轴元素步长；四列步长表可逐层覆盖。
    uint64_t correctionTokenStride; // correction_ref 的 token 轴 S 的元素步长；四列步长表可逐层覆盖。
    uint64_t correctionVStride; // correction_ref 的 V 轴元素步长；四列步长表可逐层覆盖。
    uint64_t kgHeadStride; // 交错 K/G 布局的默认 HK 轴元素步长 S × 2 × KeyDim；当前寻址使用各自的 pitch。
    uint64_t kgTokenStride; // 交错 K/G 布局的默认 token 轴元素步长 2 × KeyDim；当前寻址使用各自的 pitch。
    uint32_t channels; // 每个卷积状态块的通道数 C。
    uint32_t history; // 卷积状态沿时间轴的长度 W，包含候选 token 所占的位置。
    uint32_t cacheTokens; // 每个块可缓存的候选 token 数 S。
    uint32_t rowsPerAiv; // 单个 AIV 负责的状态矩阵 V 行数，A2/A3 为 64，A5 为 128。
    uint32_t tokensPerSlot; // 单个 UB 输入缓冲槽可容纳的 token 数，A2/A3 为 16，A5 为 8。
    uint32_t convLayout; // 卷积状态布局，0 为 PCW [P,C,W]，1 为 PWC [P,W,C]。
    uint32_t stateBf16; // 状态池的存储类型标志，1 为 BF16，0 为 FP32。
    uint32_t correctionBf16; // correction 的存储类型标志，1 为 BF16，0 为 FP32。
    uint32_t kgBf16; // K 和 G 共用的存储类型标志，1 为 BF16，0 为 FP32。
    uint32_t convBf16; // 卷积状态的存储类型标志，1 为 BF16，0 为 FP32。
    uint32_t stateFields; // 每层状态表字段数，1 表示仅基址，5 表示基址加 P/HV/V/K 四轴步长。
    uint32_t correctionFields; // 每层 correction 步长表字段数，1 表示仅 P 轴，4 表示 P/HV/S/V 四轴。
    uint64_t tablePitch[7]; // 七张 INT64 表沿层轴的元素步长，依次对应状态基址、correction 基址及块步长、卷积基址及块/通道/token 步长。
    uint64_t stateFieldPitch; // 五列状态表同一层内相邻字段间的步长，以 INT64 元素计。
    uint64_t correctionFieldPitch; // 四列 correction 步长表同一层内相邻字段间的步长，以 INT64 元素计。
    uint64_t requestPitch[5]; // 五个 INT32 请求向量各自的元素步长，依次对应源块、提交长度、最终块、边界块、边界长度。
    uint64_t keyPitch[5]; // K 视图沿 [D,P,HK,S,K] 五个轴的实际元素步长。
    uint64_t gatePitch[5]; // G 视图沿 [D,P,HK,S,K] 五个轴的实际元素步长。
    uint64_t valueHeadsPerKeyHead; // 共享一个 key head 的 value head 数 HV/HK；value head 索引整除该值即为 key head 索引。
};

struct CommitCompileInfo {
};
} // namespace KdaRecoverssm
