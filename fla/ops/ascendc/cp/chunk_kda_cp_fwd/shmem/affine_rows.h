// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "kernel_operator.h"

#if defined(__DAV_C310_VEC__) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201)
namespace KcpShmem {
using namespace AscendC;

__aicore__ inline void MovePrefixRows(GM_ADDR destination, GM_ADDR source, uint32_t lane,
                                      uint32_t dstCols, uint32_t srcCols, GM_ADDR add = nullptr)
{
    constexpr uint32_t width = 128;
    constexpr uint32_t rowsPerLane = width / 2;
    constexpr uint16_t tileRows = 16;
    constexpr uint32_t tileElements = tileRows * width;
    constexpr uint16_t blocks = width * sizeof(float) / 32;
    const DataCopyParams load{tileRows, blocks, static_cast<uint16_t>((srcCols / width - 1) * blocks), 0};
    const DataCopyParams store{tileRows, blocks, 0, static_cast<uint16_t>((dstCols / width - 1) * blocks)};
    const DataCopyParams loadAdd{tileRows, blocks, blocks, 0};
    LocalTensor<float> tile(TPosition::VECCALC, 0, 2 * tileElements);
    GlobalTensor<float> src, dst, residual;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(source));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(destination));
    if (add != nullptr) {
        residual.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(add));
    }
    for (uint32_t row = lane * rowsPerLane; row < (lane + 1) * rowsPerLane; row += tileRows) {
        DataCopy(tile, src[row * srcCols], load);
        if (add != nullptr) {
            DataCopy(tile[tileElements], residual[row * 2 * width], loadAdd);
            PipeBarrier<PIPE_ALL>();
            Add(tile, tile, tile[tileElements], tileElements);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[row * dstCols], tile, store);
        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace KcpShmem
#endif
