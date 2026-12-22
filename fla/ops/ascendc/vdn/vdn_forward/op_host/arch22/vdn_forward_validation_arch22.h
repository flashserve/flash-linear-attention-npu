// SPDX-License-Identifier: BSD-3-Clause
#ifndef VDN_FORWARD_VALIDATION_ARCH22_H
#define VDN_FORWARD_VALIDATION_ARCH22_H

#include "../op_tiling/vdn_forward_tiling.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <sstream>
#include <string>
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace optiling {
namespace {
namespace vdn_forward_arch22 {

constexpr const char *OP_NAME = "VdnForward";
constexpr int64_t HEAD_DIM_128 = 128;
constexpr int64_t MAX_FRAMES = 1024;
constexpr int64_t MAX_HEADS = 64;
constexpr int64_t MAX_WIDTH = 65536;
constexpr int64_t MAX_TEXT = 65536;

enum InputIndex : size_t {
    INPUT_Q_IDX = 0,
    INPUT_K_IDX,
    INPUT_V_IDX,
    INPUT_BETA_IDX,
    INPUT_BOUNDS_IDX,
    INPUT_FRAME_MEAN_IDX,
    INPUT_DOWN_WEIGHT_IDX,
    INPUT_UP_WEIGHT_IDX,
    INPUT_DT_BIAS_IDX,
    INPUT_A_LOG_IDX,
    INPUT_TEXT_K_IDX,
    INPUT_TEXT_V_IDX,
    INPUT_TEXT_BETA_IDX,
    INPUT_K_SPATIAL_IDX,
    INPUT_K_TEMPORAL_IDX,
    INPUT_V_SPATIAL_IDX,
    INPUT_V_TEMPORAL_IDX,
};

constexpr const char *INPUT_NAMES[] = {
    "q",     "k",      "v",      "beta",      "bounds",    "frame_mean", "down_weight", "up_weight",  "dt_bias",
    "a_log", "text_k", "text_v", "text_beta", "k_spatial", "k_temporal", "v_spatial",   "v_temporal",
};

bool ValidateShape(const char *name, const gert::StorageShape *shape, std::initializer_list<int64_t> expected)
{
    if (shape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, name);
        return false;
    }
    const auto &actual = shape->GetOriginShape();
    bool matches = actual.GetDimNum() == expected.size();
    size_t axis = 0;
    for (int64_t dim : expected) {
        matches = matches && actual.GetDim(axis++) == dim;
    }
    if (!matches) {
        std::ostringstream received;
        std::ostringstream required;
        for (size_t i = 0; i < actual.GetDimNum(); ++i) {
            received << (i ? "," : "[") << actual.GetDim(i);
        }
        axis = 0;
        for (int64_t dim : expected) {
            required << (axis++ ? "," : "[") << dim;
        }
        const auto actualShape = actual.GetDimNum() == 0 ? "[]" : received.str() + "]";
        const auto expectedShape = required.str() + "]";
        OP_LOGE_FOR_INVALID_SHAPE(OP_NAME, name, actualShape.c_str(), expectedShape.c_str());
    }
    return matches;
}

bool ValidateVideo(const gert::TilingContext *context, VdnForwardTilingData &tiling)
{
    for (size_t i = INPUT_Q_IDX; i <= INPUT_A_LOG_IDX; ++i) {
        if (!context->GetInputShape(i) || !context->GetInputDesc(i)) {
            OP_LOGE_WITH_INVALID_INPUT(OP_NAME, INPUT_NAMES[i]);
            return false;
        }
        const auto dtype = context->GetInputDesc(i)->GetDataType();
        const auto expected = i == INPUT_BOUNDS_IDX ? ge::DT_INT64 : ge::DT_BF16;
        if (dtype != expected && !(i >= INPUT_FRAME_MEAN_IDX && dtype == ge::DT_FLOAT)) {
            const auto actual = std::to_string(static_cast<int>(dtype));
            const char *types = i >= INPUT_FRAME_MEAN_IDX ? "BF16 or FP32" : (i == INPUT_BOUNDS_IDX ? "INT64" : "BF16");
            OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, INPUT_NAMES[i], actual.c_str(), types);
            return false;
        }
    }
    const auto &q = context->GetInputShape(INPUT_Q_IDX)->GetOriginShape();
    const auto &mean = context->GetInputShape(INPUT_FRAME_MEAN_IDX)->GetOriginShape();
    if (q.GetDimNum() != 4 || mean.GetDimNum() != 2) {
        const auto rank = std::to_string(q.GetDimNum()) + "," + std::to_string(mean.GetDimNum());
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "q/frame_mean rank", rank.c_str(), "4,2");
        return false;
    }
    const int64_t frames = q.GetDim(0), tokens = q.GetDim(1), heads = q.GetDim(2), width = mean.GetDim(1);
    if (frames < 1 || frames > MAX_FRAMES || heads < 1 || heads > MAX_HEADS || tokens < 1 ||
        tokens > INT32_MAX / (heads * HEAD_DIM_128) || width < 1 || width > MAX_WIDTH) {
        const auto actual = std::to_string(frames) + "," + std::to_string(tokens) + "," + std::to_string(heads) + "," +
                            std::to_string(width);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            OP_NAME, "F/S/H/W", actual.c_str(),
            "1 <= F <= 1024, 1 <= S <= INT32_MAX/(H*128), 1 <= H <= 64, 1 <= W <= 65536");
        return false;
    }
    for (size_t i = INPUT_Q_IDX; i <= INPUT_V_IDX; ++i) {
        if (!ValidateShape(INPUT_NAMES[i], context->GetInputShape(i), {frames, tokens, heads, HEAD_DIM_128})) {
            return false;
        }
    }
    tiling.set_frames(frames);
    tiling.set_heads(heads);
    tiling.set_width(width);
    int32_t alphaBf16 = 0;
    for (size_t i = INPUT_FRAME_MEAN_IDX; i <= INPUT_A_LOG_IDX; ++i) {
        if (context->GetInputDesc(i)->GetDataType() == ge::DT_BF16) {
            alphaBf16 |= 1 << (i - INPUT_FRAME_MEAN_IDX);
        }
    }
    tiling.set_alphaBf16(alphaBf16);
    const auto check = [context](size_t i, std::initializer_list<int64_t> shape) {
        return ValidateShape(INPUT_NAMES[i], context->GetInputShape(i), shape);
    };
    if (!context->GetOutputDesc(0) || context->GetOutputDesc(0)->GetDataType() != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, "out", "missing or non-BF16", "BF16");
        return false;
    }
    return check(INPUT_BETA_IDX, {frames, heads, tokens}) && check(INPUT_BOUNDS_IDX, {frames, 2}) &&
           check(INPUT_FRAME_MEAN_IDX, {frames, width}) && check(INPUT_DOWN_WEIGHT_IDX, {HEAD_DIM_128, width}) &&
           check(INPUT_UP_WEIGHT_IDX, {heads * HEAD_DIM_128, HEAD_DIM_128}) &&
           check(INPUT_DT_BIAS_IDX, {heads * HEAD_DIM_128}) && check(INPUT_A_LOG_IDX, {heads}) &&
           ValidateShape("out", context->GetOutputShape(0), {frames, heads, tokens, HEAD_DIM_128});
}

bool ValidateText(const gert::TilingContext *context, VdnForwardTilingData &tiling)
{
    const auto *key = context->GetOptionalInputShape(INPUT_TEXT_K_IDX);
    if (key == nullptr) {
        return !context->GetOptionalInputShape(INPUT_TEXT_V_IDX) &&
               !context->GetOptionalInputShape(INPUT_TEXT_BETA_IDX);
    }
    if (key->GetOriginShape().GetDimNum() != 3) {
        return false;
    }
    const int64_t length = key->GetOriginShape().GetDim(0), heads = tiling.get_heads();
    if (length < 1 || length > MAX_TEXT) {
        return false;
    }
    tiling.set_length(length);
    for (size_t i = INPUT_TEXT_K_IDX; i <= INPUT_TEXT_BETA_IDX; ++i) {
        const auto *shape = context->GetOptionalInputShape(i);
        const auto *desc = context->GetOptionalInputDesc(i);
        const bool beta = i == INPUT_TEXT_BETA_IDX;
        if (!desc || desc->GetDataType() != ge::DT_BF16 ||
            !(beta ? ValidateShape(INPUT_NAMES[i], shape, {heads, length}) :
                     ValidateShape(INPUT_NAMES[i], shape, {length, heads, HEAD_DIM_128}))) {
            return false;
        }
        const auto *strides = context->GetOptionalInputStride(i);
        const bool dense = !strides || strides->GetDimNum() == 0;
        if (!dense && (strides->GetDimNum() != (beta ? 2U : 3U) || (!beta && strides->GetStride(2) != 1))) {
            return false;
        }
        // 长度为 1 的轴不参与访存，在缩窄索引前统一步长。
        const int64_t rows = beta ? heads : length, cols = beta ? length : heads, width = beta ? 1 : HEAD_DIM_128;
        const int64_t col = dense || cols == 1 ? width : strides->GetStride(1);
        if (col < width || col > (INT32_MAX - width) / std::max<int64_t>(cols - 1, 1)) {
            return false;
        }
        const int64_t span = (cols - 1) * col + width;
        const int64_t row = dense || rows == 1 ? (beta ? length : span) : strides->GetStride(0);
        if (row < (beta ? 1 : span) || row > INT32_MAX || (rows - 1) * row + span > INT32_MAX) {
            return false;
        }
        tiling.get_textStride()[(i - INPUT_TEXT_K_IDX) * 2] = row;
        tiling.get_textStride()[(i - INPUT_TEXT_K_IDX) * 2 + 1] = col;
    }
    return true;
}

enum AttrIndex : size_t {
    GRID_H = 0,
    GRID_W,
    FRAME_TILE,
};

bool ValidateGeometry(const gert::TilingContext *context, VdnForwardTilingData &tiling, int64_t &frameTile)
{
    const auto *attrs = context->GetAttrs();
    if (!attrs) {
        return false;
    }
    const auto *gh = attrs->GetAttrPointer<int64_t>(GRID_H);
    const auto *gw = attrs->GetAttrPointer<int64_t>(GRID_W);
    const auto *tile = attrs->GetAttrPointer<int64_t>(FRAME_TILE);
    const int64_t s = context->GetInputShape(INPUT_Q_IDX)->GetOriginShape().GetDim(1);
    if (!gh || !gw || !tile || *gh < 1 || *gh > s || *gw < 1 || *gw > s || (*gh) * (*gw) != s || *tile < 0 ||
        *tile > MAX_FRAMES || (*tile & (*tile - 1)) != 0) {
        const auto actual = gh && gw && tile ?
                                std::to_string(*gh) + "," + std::to_string(*gw) + "," + std::to_string(*tile) :
                                "missing";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "grid_h/grid_w/frame_tile", actual.c_str(),
                                               "positive grid with H*W=S, tile 0 or a power of two up to 1024");
        return false;
    }
    tiling.set_gridH(*gh);
    tiling.set_gridW(*gw);
    tiling.set_conv(context->GetOptionalInputShape(INPUT_K_SPATIAL_IDX) != nullptr);
    frameTile = *tile;
    const int64_t channels = tiling.get_heads() * HEAD_DIM_128;
    for (size_t i = INPUT_K_SPATIAL_IDX; i <= INPUT_V_TEMPORAL_IDX; ++i) {
        const auto *shape = context->GetOptionalInputShape(i);
        const auto *desc = context->GetOptionalInputDesc(i);
        if (!tiling.get_conv() && !shape) {
            continue;
        }
        const bool spatial = i == INPUT_K_SPATIAL_IDX || i == INPUT_V_SPATIAL_IDX;
        if (!tiling.get_conv() || !desc || desc->GetDataType() != ge::DT_BF16 ||
            !(spatial ? ValidateShape(INPUT_NAMES[i], shape, {channels, 1, 5, 5}) :
                        ValidateShape(INPUT_NAMES[i], shape, {channels, 5}))) {
            return false;
        }
    }
    return true;
}

} // namespace vdn_forward_arch22
} // namespace
} // namespace optiling

#endif // VDN_FORWARD_VALIDATION_ARCH22_H
