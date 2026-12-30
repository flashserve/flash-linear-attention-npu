// 提供状态行和连续向量在 GM 与 UB 之间搬运的公共 DMA 函数。

#pragma once

#include "kernel_operator.h"
#include "kda_recoverssm_commit_compact_fused_tiling.h"

namespace KdaRecoverssm
{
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

// 搬运 rows 行长度为 KeyDim 的状态数据，支持任意非负 GM 行步长与指定 UB 行字节跨距。
template <bool Load, uint32_t UbRowBytes, typename T>
__aicore__ inline void TransferStateRows(AscendC::GlobalTensor<T> gm, AscendC::LocalTensor<T> ub,
                                         uint32_t rows, uint64_t gmStride)
{
    using namespace AscendC;
    constexpr uint32_t rowBytes = KeyDim * sizeof(T);
    constexpr uint32_t ubGapBlocks = (UbRowBytes - rowBytes) / CopyBlockBytes;
    constexpr uint32_t ubRowElems = UbRowBytes / sizeof(T);
    const bool aligned = (reinterpret_cast<uint64_t>(gm.GetPhyAddr()) & (CopyBlockBytes - 1ULL)) == 0ULL;
    if (gmStride == KeyDim) {
        if constexpr (ubGapBlocks == 0) {
            if (aligned) {
                if constexpr (Load) {
                    DataCopy(ub, gm, rows * KeyDim);
                } else {
                    DataCopy(gm, ub, rows * KeyDim);
                }
            } else {
                const DataCopyExtParams dense{1, rows * rowBytes, 0, 0, 0};
                if constexpr (Load) {
                    DataCopyPad(ub, gm, dense, {false, 0, 0, 0});
                } else {
                    DataCopyPad(gm, ub, dense);
                }
            }
            return;
        }
        if (aligned) {
            constexpr uint16_t rowBlocks = rowBytes / CopyBlockBytes;
            const DataCopyParams params{static_cast<uint16_t>(rows), rowBlocks,
                                        Load ? static_cast<uint16_t>(0) : static_cast<uint16_t>(ubGapBlocks),
                                        Load ? static_cast<uint16_t>(ubGapBlocks) : static_cast<uint16_t>(0)};
            if constexpr (Load) {
                DataCopy(ub, gm, params);
            } else {
                DataCopy(gm, ub, params);
            }
            return;
        }
        const DataCopyExtParams tiled{static_cast<uint16_t>(rows), rowBytes,
                                      Load ? 0U : ubGapBlocks, Load ? ubGapBlocks : 0U, 0};
        if constexpr (Load) {
            DataCopyPad(ub, gm, tiled, {false, 0, 0, 0});
        } else {
            DataCopyPad(gm, ub, tiled);
        }
        return;
    }
    if (gmStride > KeyDim && (gmStride - KeyDim) <= UINT32_MAX / sizeof(T)) {
        const uint32_t gmGapBytes = static_cast<uint32_t>((gmStride - KeyDim) * sizeof(T));
        if (aligned && (gmGapBytes & (CopyBlockBytes - 1U)) == 0U) {
            const uint32_t gmGapBlocks = gmGapBytes / CopyBlockBytes;
            if (gmGapBlocks <= UINT16_MAX) {
                constexpr uint16_t rowBlocks = rowBytes / CopyBlockBytes;
                const DataCopyParams params{
                    static_cast<uint16_t>(rows), rowBlocks,
                    Load ? static_cast<uint16_t>(gmGapBlocks) : static_cast<uint16_t>(ubGapBlocks),
                    Load ? static_cast<uint16_t>(ubGapBlocks) : static_cast<uint16_t>(gmGapBlocks)};
                if constexpr (Load) {
                    DataCopy(ub, gm, params);
                } else {
                    DataCopy(gm, ub, params);
                }
                return;
            }
        }
        const DataCopyExtParams tiled{static_cast<uint16_t>(rows), rowBytes,
                                      Load ? gmGapBytes : ubGapBlocks,
                                      Load ? ubGapBlocks : gmGapBytes, 0};
        if constexpr (Load) {
            DataCopyPad(ub, gm, tiled, {false, 0, 0, 0});
        } else {
            DataCopyPad(gm, ub, tiled);
        }
        return;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        TransferVector<Load>(gm[static_cast<uint64_t>(r) * gmStride], ub[r * ubRowElems], KeyDim);
    }
}

// 搬运 count 个 token、每个长度为 Elems 的连续尾轴片段（支持任意非负 tokenStride）。
template <uint32_t Elems, typename T>
__aicore__ inline void LoadStridedTokens(AscendC::GlobalTensor<T> gm, AscendC::LocalTensor<T> ub,
                                         uint32_t count, uint64_t tokenStride)
{
    using namespace AscendC;
    constexpr uint32_t rowBytes = Elems * sizeof(T);
    static_assert(rowBytes % CopyBlockBytes == 0);
    const bool aligned = (reinterpret_cast<uint64_t>(gm.GetPhyAddr()) & (CopyBlockBytes - 1ULL)) == 0ULL;
    if (tokenStride == Elems) {
        if (aligned) {
            DataCopy(ub, gm, count * Elems);
        } else {
            TransferVector<true>(gm, ub, count * Elems);
        }
        return;
    }
    if (count == 1U) {
        if (aligned) {
            DataCopy(ub, gm, Elems);
        } else {
            TransferVector<true>(gm, ub, Elems);
        }
        return;
    }
    if (tokenStride > Elems && (tokenStride - Elems) <= UINT32_MAX / sizeof(T)) {
        const uint32_t gapBytes = static_cast<uint32_t>((tokenStride - Elems) * sizeof(T));
        if (aligned && (gapBytes & (CopyBlockBytes - 1U)) == 0U) {
            const uint32_t gapBlocks = gapBytes / CopyBlockBytes;
            if (gapBlocks <= UINT16_MAX) {
                constexpr uint16_t rowBlocks = rowBytes / CopyBlockBytes;
                DataCopy(ub, gm, {static_cast<uint16_t>(count), rowBlocks, static_cast<uint16_t>(gapBlocks), 0});
                return;
            }
        }
        const DataCopyExtParams tiled{static_cast<uint16_t>(count), rowBytes, gapBytes, 0, 0};
        DataCopyPad(ub, gm, tiled, {false, 0, 0, 0});
        return;
    }
    for (uint32_t t = 0; t < count; ++t) {
        TransferVector<true>(gm[static_cast<uint64_t>(t) * tokenStride], ub[t * Elems], Elems);
    }
}
} // 命名空间 KdaRecoverssm
