// 提供状态行和连续向量在 GM 与 UB 之间搬运的公共 DMA 函数。

#pragma once

#include "kernel_operator.h"
#include "kda_recoverssm_commit_compact_fused_tiling.h"

namespace KdaRecoverssm
{
// 只搬运逻辑有效元素，UB 视图保留自己的行间填充。
// GM 行步长无法用一次带步长的 DMA 表达时返回 false。
template <bool Load, typename T>
__aicore__ inline bool TransferStateRows(AscendC::GlobalTensor<T> gm, AscendC::LocalTensor<T> ub,
                                        uint32_t rows, uint64_t gmStride)
{
    using namespace AscendC;
    constexpr uint32_t rowBytes = KeyDim * sizeof(T);
    constexpr uint32_t ubGap = sizeof(T) == sizeof(float) ? (StateRowBytes - rowBytes) / CopyBlockBytes : 0;
    if (gmStride < KeyDim || gmStride - KeyDim > UINT32_MAX / sizeof(T)) {
        return false;
    }
    if constexpr (ubGap == 0) {
        if (gmStride == KeyDim) {
            const DataCopyExtParams dense{1, rows * rowBytes, 0, 0, 0};
            if constexpr (Load) {
                DataCopyPad(ub, gm, dense, {false, 0, 0, 0});
            } else {
                DataCopyPad(gm, ub, dense);
            }
            return true;
        }
    }
    const uint32_t gmGap = (gmStride - KeyDim) * sizeof(T);
    const DataCopyExtParams tiled{static_cast<uint16_t>(rows), rowBytes, Load ? gmGap : ubGap,
                                  Load ? ubGap : gmGap, 0};
    if constexpr (Load) {
        DataCopyPad(ub, gm, tiled, {false, 0, 0, 0});
    } else {
        DataCopyPad(gm, ub, tiled);
    }
    return true;
}

// 按 Load 指定的方向，用单个 DMA 块搬运一段连续向量。
template <bool Load, typename T>
__aicore__ inline void TransferVector(AscendC::GlobalTensor<T> gm, AscendC::LocalTensor<T> ub, uint32_t count)
{
    using namespace AscendC;
    const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    if constexpr (Load) {
        DataCopyPad(ub, gm, params, {false, 0, 0, 0});
    } else {
        DataCopyPad(gm, ub, params);
    }
}
} // 命名空间 KdaRecoverssm
