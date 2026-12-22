// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_TILING_ARCH22_H
#define VDN_FORWARD_TILING_ARCH22_H

#include "../op_tiling/vdn_forward_tiling.h"
#include "vdn_forward_validation_arch22.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace optiling {
namespace {
namespace vdn_forward_arch22 {

constexpr int64_t MATRIX = HEAD_DIM_128 * HEAD_DIM_128;
constexpr int64_t FEATURE_BYTES = 512LL << 20;
constexpr int64_t MATRIX_BYTES = 128LL << 20;
constexpr int64_t MAX_CUBE_TOKENS = 7792;

bool PlanPanels(VdnForwardTilingData &tiling, int64_t frameTile)
{
    const int64_t s = int64_t(tiling.get_gridH()) * tiling.get_gridW();
    const int64_t channels = tiling.get_heads() * HEAD_DIM_128;
    tiling.set_cubeConv(tiling.get_conv() && s <= MAX_CUBE_TOKENS);
    const int64_t stride = s * channels;
    // 整段视频能寻址时，两端裁掉越界邻帧。否则为内部帧块的两侧各保留两帧。
    const int64_t indexedFrames = INT32_MAX / stride;
    const int64_t halo = tiling.get_conv() ? 4 : 0;
    const int64_t available = indexedFrames >= tiling.get_frames() ? tiling.get_frames() : indexedFrames - halo;
    if (available < 1) {
        return false;
    }
    const auto capacity =
        std::max<int64_t>(1, std::min(FEATURE_BYTES / (2 * stride), MATRIX_BYTES / (4 * tiling.get_heads() * MATRIX)));
    const auto limit = std::min({available, capacity, frameTile ? frameTile : int64_t(tiling.get_frames())});
    const auto panels = (tiling.get_frames() + limit - 1) / limit;
    tiling.set_tile((tiling.get_frames() + panels - 1) / panels);
    if (std::min<int64_t>(tiling.get_frames(), tiling.get_tile() + halo) > indexedFrames) {
        return false;
    }
    // 头数较小时缩短读出分块，让向量准备和矩阵投影重叠。
    const int groups = tiling.get_heads() <= 8 ? 4 : 2;
    tiling.set_bridgePanel(std::clamp(4 * ((tiling.get_frames() + 2 * groups) / (4 * groups)), 1, tiling.get_tile()));
    return true;
}

int NewtonSteps(double scale)
{
    return static_cast<int>(std::ceil(std::log2(std::log(1e-7) / std::log1p(-scale))));
}

void PlanNewton(VdnForwardTilingData &tiling)
{
    constexpr double margin = 33.0 / 32.0;
    const double c = 2.0 / (2.0 + tiling.get_gridH() * tiling.get_gridW() * margin);
    tiling.set_twiceScale(static_cast<float>(2 * c));
    tiling.set_negativeScaleSquared(static_cast<float>(-c * c));
    tiling.set_steps(NewtonSteps(c) - 1); // 视频分支直接构造第一次迭代的结果。
    if (tiling.get_length()) {
        const double textScale = 2.0 / (2.0 + tiling.get_length() * (tiling.get_length() > 4096 ? margin : 1.0));
        tiling.set_textScale(static_cast<float>(textScale));
        tiling.set_textSteps(NewtonSteps(textScale));
    }
}

uint64_t PlanWorkspace(VdnForwardTilingData &tiling, int64_t cores)
{
    using namespace VdnBuffer;
    const int64_t frames = tiling.get_frames(), heads = tiling.get_heads(), tile = tiling.get_tile(),
                  length = tiling.get_length();
    const int64_t stride = heads * tiling.get_gridH() * tiling.get_gridW() * HEAD_DIM_128;
    const int64_t planes = tiling.get_conv() ? std::min(frames, tile + 4) * stride : 0;
    const int64_t filter = tiling.get_conv() ? heads * 8 * 25 * 16 * 16 : 0;
    const int64_t time = tiling.get_conv() ? heads * HEAD_DIM_128 * 5 : 0;
    const int64_t volume = std::max(tile * stride, length * HEAD_DIM_128);
    const int64_t projection =
        (frames + HEAD_DIM_128) * tiling.get_width() + heads * MATRIX + heads * HEAD_DIM_128 + heads + 40;
    const int64_t block = tile * heads * MATRIX;
    const int64_t bank = (frames + 1) * heads * MATRIX;

    // 扫描矩阵覆盖全视频。文本初态与双缓冲读出复用特征、求逆临时区。
    static_assert(BufferCount - Alpha == 29, "Keep offsets in the registered tiling data in sync");
    uint64_t bytes = 0;
    auto reserve = [&](Buffer id, uint64_t size) {
        tiling.get_offsets()[id - Alpha] = bytes;
        // FP32 矩阵每行 512 字节，Cube 搬入与 Fixpipe 写出均保持行对齐。
        bytes += (size + 511) & ~uint64_t{511};
    };
    reserve(Alpha, 4 * frames * heads * HEAD_DIM_128);
    reserve(Seed, tiling.get_length() ? 4 * heads * MATRIX : 0);
    reserve(ConvOffsets, tiling.get_cubeConv() ? 4 * GATHER_COUNT : 0);
    reserve(Packed, 2 * std::max(planes, length * heads));
    reserve(Filter, 2 * filter);
    reserve(ConvOut, 2 * planes);
    reserve(Panel, 2 * planes);
    reserve(KTime, 2 * time);
    reserve(VTime, 2 * time);
    reserve(Key, 2 * volume);
    reserve(Value, 2 * volume);
    reserve(Query, 2 * std::max(volume, planes));
    reserve(K32, 4 * std::max(volume, projection));
    reserve(WK32, 4 * volume);
    reserve(GramA, 4 * block);
    reserve(B16, 2 * block);
    reserve(B32, 4 * std::max(block, filter / 2));
    reserve(SystemMatrix, 4 * block);
    reserve(First, 4 * block);
    reserve(Inv, 4 * block);
    reserve(Eye, 4 * MATRIX);
    reserve(TwoEye, 4 * MATRIX);
    reserve(Work, 4 * cores * 6 * MATRIX);
    reserve(Trans, 4 * frames * heads * MATRIX);
    reserve(Prefix, 4 * bank);
    reserve(Suffix, 4 * bank);
    reserve(LogsTmp, 4 * 3 * frames * heads * HEAD_DIM_128);
    reserve(Logs, 4 * (frames + 1) * heads * HEAD_DIM_128);
    reserve(State, 2 * block);
    return bytes;
}

} // namespace vdn_forward_arch22
} // namespace
} // namespace optiling

#endif // VDN_FORWARD_TILING_ARCH22_H
