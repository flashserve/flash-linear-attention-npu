// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. flashgdn_fwd 有限槽原生融合的 host/device 合同。
#ifndef FLA_FLASHGDN_FWD_TILING_DATA_H
#define FLA_FLASHGDN_FWD_TILING_DATA_H

#include <cstddef>
#include <cstdint>
#include "flashgdn_fwd_dependency.h"
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_h/op_kernel/chunk_fwd_h_struct.h)
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_o/op_kernel/chunk_fwd_o_struct.h)

namespace FlashGdn {

constexpr uint64_t kAbiVersion = 3;
constexpr uint64_t kChunkSize = 64;
constexpr uint64_t kHeadDim = 128;

// 所有 stride 均以元素计；Q/K/V 的 feature stride 已由 host 保证为 1。
// TND 的 batch stride 为 0，token stride 对应拼接后的总 token 轴。
struct InputStrides {
    uint64_t batch;
    uint64_t token;
    uint64_t head;
};

struct FlashGdnFwdTilingData {
    uint64_t abiVersion;
    uint64_t batch;
    uint64_t tokens;
    uint64_t sequenceCount;
    uint64_t keyHeads;
    uint64_t valueHeads;
    uint64_t isVarlen;
    uint64_t hasInitialState;
    uint64_t cubeCores;
    uint64_t slots;
    uint64_t windowTokens;       // 正的 64 倍数；与 H/O 局部 dense tiling 一致。
    uint64_t cuSeqlensStride;    // int64 cu_seqlens 的元素步长。
    InputStrides qStrides;
    InputStrides kStrides;
    InputStrides vStrides;
    InputStrides gStrides;
    InputStrides betaStrides;

    // 以下偏移均相对于 GetUserWorkspace(workspace)，全部按 512 字节对齐。
    // Q/K 按 keySlots 收集，同组 value slot 共享；W/U/A 保留原生 BF16 舍入。
    uint64_t qOffset;            // BF16 [keySlots, windowTokens, 128]
    uint64_t kOffset;
    uint64_t vOffset;
    uint64_t rawGOffset;         // FP32 [slots, windowTokens]
    uint64_t betaOffset;
    uint64_t gCumsumOffset;
    uint64_t aOffset;            // BF16 [slots, windowTokens, 64]
    uint64_t wOffset;
    uint64_t uOffset;
    uint64_t hOffset;            // BF16 [windowTokens/64, slots, 128, 128]
    uint64_t vNewOffset;
    uint64_t oOffset;            // BF16 [slots, windowTokens, 128]
    uint64_t state0Offset;       // FP32 [slots, 128, 128]
    uint64_t state1Offset;
    uint64_t scratchOffset;      // 三阶段串行复用，容量取各自 scratch 的最大值。
    uint64_t scratchBytes;
    uint64_t userWorkspaceBytes;

    // 仅组件验收使用：0=完整；1=收集后；2=Prepare 后；3=H 后。
    // 非零时只处理首个 wave/window，正式调用固定为 0。
    uint64_t stageLimit;
    uint64_t keySlots;          // 局部 HK；slots/keySlots 整除原始 HV/HK。

    // 原生阶段均按局部 dense B=1、HK=keySlots、HV=slots、T=windowTokens 构造。
    // H 固定使用/写回 FP32 状态，O 输出局部 BNSD；两个阶段的 workspace
    // offset 相对于 scratchOffset，libApiWorkSpaceSize 传 0 后复用原处理器。
    ChunkFwdHPlainTilingData hTiling;
    GDN::ChunkFwdOTilingData oTiling;
};

static_assert(offsetof(FlashGdnFwdTilingData, hTiling) % 8 == 0,
              "H tiling must retain its native alignment");
static_assert(offsetof(FlashGdnFwdTilingData, oTiling) % 8 == 0,
              "O tiling must retain its native alignment");

} // namespace FlashGdn
#endif
