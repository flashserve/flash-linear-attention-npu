// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "flashgdn_features.h"

namespace FlashGdn::Features {
#if defined(__DAV_C220_VEC__)
// 每个完整矩阵由一个 AIV 独占。转置前先读取整个矩阵，允许 h 原位交换 K/V 轴。
// FP32 输入和转置结果各 64 KiB；8 KiB 的 Gather 索引在每 16 行间复用。
template<bool FromBf16, bool ToBf16>
__aicore__ inline void ConvertStates(GM_ADDR src, GM_ADDR dst, uint64_t count, bool transpose)
{
    using namespace AscendC;
    constexpr uint32_t dim = 128, tile = dim * dim, rows = 16;
    const uint64_t id = GetBlockIdx();
    if (id >= count) return;
    const uint64_t stride = static_cast<uint64_t>(GetBlockNum()) * GetSubBlockNum();
    auto x = LocalTensor<float>(TPosition::VECCALC, 0, tile);
    auto y = LocalTensor<float>(TPosition::VECCALC, tile * 4, tile);
    auto indices = LocalTensor<int32_t>(TPosition::VECCALC, tile * 8, rows * dim);
    if (transpose) {
        // HT 和 h 可能相邻执行。下一次标量初始化前，先等上一轮 Gather 读完索引。
        Fence<HardEvent::V_S>();
        CreateVecIndex(indices, int32_t{0}, dim);
        PipeBarrier<PIPE_V>();
        Muls(indices, indices, int32_t{512}, dim);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 1; i < rows; ++i) {
            Adds(indices[i * dim], indices, static_cast<int32_t>(i * 4), dim);
        }
        PipeBarrier<PIPE_V>();
    }
    // BF16 从 y 搬入，FP32 从 x 搬入；转置与窄化各交换一次输出槽。
    const bool outputInY = ToBf16 ? !transpose : transpose;
    const bool sameSlot = FromBf16 == outputInY;
    for (uint64_t m = id; m < count; m += stride) {
        if constexpr (FromBf16) {
            GlobalTensor<bfloat16_t> input;
            input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(src));
            DataCopy(y.ReinterpretCast<bfloat16_t>(), input[m * tile], tile);
            Fence<HardEvent::MTE2_V>();
            Cast(x, y.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, tile);
            PipeBarrier<PIPE_V>();
        } else {
            GlobalTensor<float> input;
            input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
            DataCopy(x, input[m * tile], tile);
            Fence<HardEvent::MTE2_V>();
        }
        if (transpose) {
            for (uint32_t i = 0; i < dim; i += rows) {
                Gather(y[i * dim], x, indices.ReinterpretCast<uint32_t>(), i * 4, rows * dim);
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (ToBf16) {
            auto result = (transpose ? x : y).ReinterpretCast<bfloat16_t>();
            Cast(result, transpose ? y : x, RoundMode::CAST_RINT, tile);
            GlobalTensor<bfloat16_t> output;
            output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dst));
            Fence<HardEvent::V_MTE3>();
            DataCopy(output[m * tile], result, tile);
        } else {
            GlobalTensor<float> output;
            output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
            Fence<HardEvent::V_MTE3>();
            DataCopy(output[m * tile], transpose ? y : x, tile);
        }
        if (m + stride >= count) break;
        if (sameSlot) {
            // 下次搬入覆盖当前写回源。下一轮的 MTE2→V 继续保护向量访问。
            Fence<HardEvent::MTE3_MTE2>();
        } else {
            // 输入已读完，可提前搬入；输出槽等本轮搬出完成后才可改写。
            Fence<HardEvent::V_MTE2>();
            Fence<HardEvent::MTE3_V>();
        }
    }
    // 下一阶段可能重新分配 x/y，不再遵循本轮的输入、输出槽约定。
    Fence<HardEvent::MTE3_MTE2>();
    Fence<HardEvent::MTE3_V>();
}
#endif
} // namespace FlashGdn::Features
