// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "err/ops_err.h"
#include "vdn_forward_tiling.h"
#include "../op_kernel/vdn_forward_buffers.h"
#include "../op_kernel/vdn_forward_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t DIM = 128;
constexpr int64_t MATRIX = DIM * DIM;
constexpr int64_t MAX_FRAMES = 1024;
constexpr int64_t MAX_HEADS = 64;
constexpr int64_t MAX_WIDTH = 65536;
constexpr int64_t MAX_TEXT = 65536;
constexpr int64_t FEATURE_BYTES = 512LL << 20;
constexpr int64_t MATRIX_BYTES = 128LL << 20;
constexpr int64_t MAX_CUBE_TOKENS = 7792;

enum Input : size_t {
    VIDEO_Q,
    VIDEO_K,
    VIDEO_V,
    VIDEO_BETA,
    BOUNDS,
    FRAME_MEAN,
    DOWN_WEIGHT,
    UP_WEIGHT,
    DT_BIAS,
    A_LOG,
    TEXT_K,
    TEXT_V,
    TEXT_BETA,
    K_SPATIAL,
    K_TEMPORAL,
    V_SPATIAL,
    V_TEMPORAL
};
enum Attr : size_t {
    GRID_H,
    GRID_W,
    FRAME_TILE
};

bool Matches(const gert::StorageShape *shape, std::initializer_list<int64_t> dims)
{
    if (!shape || shape->GetOriginShape().GetDimNum() != dims.size()) {
        return false;
    }
    size_t axis = 0;
    for (auto dim : dims) {
        if (shape->GetOriginShape().GetDim(axis++) != dim) {
            return false;
        }
    }
    return true;
}

bool ReadVideo(const gert::TilingContext *ctx, VdnForwardTilingData &t)
{
    for (size_t i = VIDEO_Q; i <= A_LOG; ++i) {
        if (!ctx->GetInputShape(i) || !ctx->GetInputDesc(i)) {
            return false;
        }
    }
    const auto &q = ctx->GetInputShape(VIDEO_Q)->GetOriginShape();
    const auto &mean = ctx->GetInputShape(FRAME_MEAN)->GetOriginShape();
    if (q.GetDimNum() != 4 || mean.GetDimNum() != 2) {
        return false;
    }
    const int64_t f = q.GetDim(0), s = q.GetDim(1), h = q.GetDim(2), w = mean.GetDim(1);
    if (f < 1 || f > MAX_FRAMES || h < 1 || h > MAX_HEADS || s < 1 || s > INT32_MAX / (h * DIM) || w < 1 ||
        w > MAX_WIDTH) {
        return false;
    }
    for (size_t i = VIDEO_Q; i <= VIDEO_V; ++i) {
        if (!Matches(ctx->GetInputShape(i), {f, s, h, DIM}) || ctx->GetInputDesc(i)->GetDataType() != ge::DT_BF16) {
            return false;
        }
    }
    t.set_frames(f);
    t.set_heads(h);
    t.set_width(w);
    int32_t alphaBf16 = 0;
    for (size_t i = FRAME_MEAN; i <= A_LOG; ++i) {
        const auto dtype = ctx->GetInputDesc(i)->GetDataType();
        if (dtype == ge::DT_BF16) {
            alphaBf16 |= 1 << (i - FRAME_MEAN);
        } else if (dtype != ge::DT_FLOAT) {
            return false;
        }
    }
    t.set_alphaBf16(alphaBf16);
    return Matches(ctx->GetInputShape(VIDEO_BETA), {f, h, s}) &&
           ctx->GetInputDesc(VIDEO_BETA)->GetDataType() == ge::DT_BF16 && Matches(ctx->GetInputShape(BOUNDS), {f, 2}) &&
           ctx->GetInputDesc(BOUNDS)->GetDataType() == ge::DT_INT64 && mean.GetDim(0) == f &&
           Matches(ctx->GetInputShape(DOWN_WEIGHT), {DIM, w}) &&
           Matches(ctx->GetInputShape(UP_WEIGHT), {h * DIM, DIM}) && Matches(ctx->GetInputShape(DT_BIAS), {h * DIM}) &&
           Matches(ctx->GetInputShape(A_LOG), {h}) && Matches(ctx->GetOutputShape(0), {f, h, s, DIM}) &&
           ctx->GetOutputDesc(0) && ctx->GetOutputDesc(0)->GetDataType() == ge::DT_BF16;
}

bool ReadText(const gert::TilingContext *ctx, VdnForwardTilingData &t)
{
    const auto *key = ctx->GetOptionalInputShape(TEXT_K);
    if (key == nullptr) {
        return !ctx->GetOptionalInputShape(TEXT_V) && !ctx->GetOptionalInputShape(TEXT_BETA);
    }
    if (key->GetOriginShape().GetDimNum() != 3) {
        return false;
    }
    const int64_t l = key->GetOriginShape().GetDim(0), h = t.get_heads();
    if (l < 1 || l > MAX_TEXT) {
        return false;
    }
    t.set_length(l);
    for (size_t i = TEXT_K; i <= TEXT_BETA; ++i) {
        const auto *shape = ctx->GetOptionalInputShape(i);
        const auto *desc = ctx->GetOptionalInputDesc(i);
        const bool beta = i == TEXT_BETA;
        if (!desc || desc->GetDataType() != ge::DT_BF16 ||
            !(beta ? Matches(shape, {h, l}) : Matches(shape, {l, h, DIM}))) {
            return false;
        }
        const auto *strides = ctx->GetOptionalInputStride(i);
        const bool dense = !strides || strides->GetDimNum() == 0;
        if (!dense && (strides->GetDimNum() != (beta ? 2U : 3U) || (!beta && strides->GetStride(2) != 1))) {
            return false;
        }
        // Singleton axes are never traversed. Canonicalize their strides before narrowing.
        const int64_t rows = beta ? h : l, cols = beta ? l : h, width = beta ? 1 : DIM;
        const int64_t col = dense || cols == 1 ? width : strides->GetStride(1);
        if (col < width || col > (INT32_MAX - width) / std::max<int64_t>(cols - 1, 1)) {
            return false;
        }
        const int64_t span = (cols - 1) * col + width;
        const int64_t row = dense || rows == 1 ? (beta ? l : span) : strides->GetStride(0);
        if (row < (beta ? 1 : span) || row > INT32_MAX || (rows - 1) * row + span > INT32_MAX) {
            return false;
        }
        t.get_textStride()[(i - TEXT_K) * 2] = row;
        t.get_textStride()[(i - TEXT_K) * 2 + 1] = col;
    }
    return true;
}

bool ReadGeometry(const gert::TilingContext *ctx, VdnForwardTilingData &t)
{
    const auto *attrs = ctx->GetAttrs();
    if (!attrs) {
        return false;
    }
    const auto *gh = attrs->GetAttrPointer<int64_t>(GRID_H);
    const auto *gw = attrs->GetAttrPointer<int64_t>(GRID_W);
    const auto *tile = attrs->GetAttrPointer<int64_t>(FRAME_TILE);
    const int64_t s = ctx->GetInputShape(VIDEO_Q)->GetOriginShape().GetDim(1);
    if (!gh || !gw || !tile || *gh < 1 || *gh > s || *gw < 1 || *gw > s || (*gh) * (*gw) != s || *tile < 0 ||
        *tile > MAX_FRAMES || (*tile & (*tile - 1)) != 0) {
        return false;
    }
    t.set_gridH(*gh);
    t.set_gridW(*gw);
    t.set_conv(ctx->GetOptionalInputShape(K_SPATIAL) != nullptr);
    t.set_cubeConv(t.get_conv() && s <= MAX_CUBE_TOKENS);
    const int64_t channels = t.get_heads() * DIM;
    for (size_t i = K_SPATIAL; i <= V_TEMPORAL; ++i) {
        const auto *shape = ctx->GetOptionalInputShape(i);
        const auto *desc = ctx->GetOptionalInputDesc(i);
        if (!t.get_conv() && !shape) {
            continue;
        }
        const bool spatial = i == K_SPATIAL || i == V_SPATIAL;
        if (!t.get_conv() || !desc || desc->GetDataType() != ge::DT_BF16 ||
            !(spatial ? Matches(shape, {channels, 1, 5, 5}) : Matches(shape, {channels, 5}))) {
            return false;
        }
    }
    const int64_t stride = s * channels;
    // When the entire video fits, the halo is clipped at its two boundaries.
    // Otherwise reserve both neighbours on each side of an interior panel.
    const int64_t indexedFrames = INT32_MAX / stride;
    const int64_t halo = t.get_conv() ? 4 : 0;
    const int64_t available = indexedFrames >= t.get_frames() ? t.get_frames() : indexedFrames - halo;
    if (available < 1) {
        return false;
    }
    const auto capacity =
        std::max<int64_t>(1, std::min(FEATURE_BYTES / (2 * stride), MATRIX_BYTES / (4 * t.get_heads() * MATRIX)));
    const auto limit = std::min({available, capacity, *tile ? *tile : int64_t(t.get_frames())});
    const auto panels = (t.get_frames() + limit - 1) / limit;
    t.set_tile((t.get_frames() + panels - 1) / panels);
    if (std::min<int64_t>(t.get_frames(), t.get_tile() + halo) > indexedFrames) {
        return false;
    }
    // Smaller readout panels overlap more work when there are few heads.
    const int groups = t.get_heads() <= 8 ? 4 : 2;
    t.set_bridgePanel(std::clamp(4 * ((t.get_frames() + 2 * groups) / (4 * groups)), 1, t.get_tile()));
    return true;
}

int NewtonSteps(double scale)
{
    return static_cast<int>(std::ceil(std::log2(std::log(1e-7) / std::log1p(-scale))));
}

void PlanNewton(VdnForwardTilingData &t)
{
    constexpr double margin = 33.0 / 32.0;
    const double c = 2.0 / (2.0 + t.get_gridH() * t.get_gridW() * margin);
    t.set_twiceScale(static_cast<float>(2 * c));
    t.set_negativeScaleSquared(static_cast<float>(-c * c));
    t.set_steps(NewtonSteps(c) - 1); // Video initializes the first iterate directly.
    if (t.get_length()) {
        const double textScale = 2.0 / (2.0 + t.get_length() * (t.get_length() > 4096 ? margin : 1.0));
        t.set_textScale(static_cast<float>(textScale));
        t.set_textSteps(NewtonSteps(textScale));
    }
}

uint64_t PlanWorkspace(VdnForwardTilingData &t, int64_t cores)
{
    using namespace VdnBuffer;
    const int64_t f = t.get_frames(), h = t.get_heads(), tile = t.get_tile(), length = t.get_length();
    const int64_t stride = h * t.get_gridH() * t.get_gridW() * DIM;
    const int64_t planes = t.get_conv() ? std::min(f, tile + 4) * stride : 0;
    const int64_t filter = t.get_conv() ? h * 8 * 25 * 16 * 16 : 0;
    const int64_t time = t.get_conv() ? h * DIM * 5 : 0;
    const int64_t volume = std::max(tile * stride, length * DIM);
    const int64_t projection = (f + DIM) * t.get_width() + h * MATRIX + h * DIM + h + 40;
    const int64_t block = tile * h * MATRIX;
    const int64_t bank = (f + 1) * h * MATRIX;

    // Only the scan matrices span all panels. Feature and Newton banks
    // are reused for the text prelude and the double-buffered readout.
    static_assert(BufferCount - Alpha == 29, "Keep offsets in the registered tiling data in sync");
    uint64_t bytes = 0;
    auto reserve = [&](Buffer id, uint64_t size) {
        t.get_offsets()[id - Alpha] = bytes;
        // Keep the 512-byte rows of FP32 matrices aligned for Cube loads and Fixpipe stores.
        bytes += (size + 511) & ~uint64_t{511};
    };
    reserve(Alpha, 4 * f * h * DIM);
    reserve(Seed, t.get_length() ? 4 * h * MATRIX : 0);
    reserve(ConvOffsets, t.get_cubeConv() ? 4 * GATHER_COUNT : 0);
    reserve(Packed, 2 * std::max(planes, length * h));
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
    reserve(Trans, 4 * f * h * MATRIX);
    reserve(Prefix, 4 * bank);
    reserve(Suffix, 4 * bank);
    reserve(LogsTmp, 4 * 3 * f * h * DIM);
    reserve(Logs, 4 * (f + 1) * h * DIM);
    reserve(State, 2 * block);
    return bytes;
}
} // namespace

static ge::graphStatus TilingVdnForward(gert::TilingContext *context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const auto cores = std::min(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2);
    OP_CHECK_IF(cores == 0,
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "No complete mixed AIC/AIV group available."),
                return ge::GRAPH_FAILED);
    VdnForwardTilingData data;
    OP_CHECK_IF(!ReadVideo(context, data),
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                            "Invalid video or projection inputs. Q/K/V require FSHD storage."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!ReadText(context, data),
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "Invalid projected text group or strides."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!ReadGeometry(context, data),
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                            "Invalid grid, short convolution, frame tile or 32-bit panel span."),
                return ge::GRAPH_FAILED);
    PlanNewton(data);
    auto *workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + PlanWorkspace(data, cores);
    context->SetBlockDim(cores);
    // All mixed blocks must be resident together at the cross-core barriers.
    context->SetScheduleMode(1);
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(DIM));
    auto *raw = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, raw);
    OP_CHECK_NULL_WITH_CONTEXT(context, raw->GetData());
    OP_CHECK_IF(raw->GetCapacity() < data.GetDataSize(),
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "Insufficient tiling data capacity."),
                return ge::GRAPH_FAILED);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(VdnForward).Tiling(TilingVdnForward);
} // namespace optiling
