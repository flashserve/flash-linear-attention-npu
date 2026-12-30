#include "chunk_kda_bwd_fused_tiling.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <string>
#include <register/op_impl_registry.h>
#include "log/log.h"
#include "platform/platform_ascendc.h"
#include <limits>

namespace optiling {
namespace {
constexpr size_t Q = 0;
constexpr size_t K = 1;
constexpr size_t V = 2;
constexpr size_t BETA = 3;
constexpr size_t G_K = 4;
constexpr size_t A_QK = 5;
constexpr size_t A_KK = 6;
constexpr size_t H = 10;
constexpr size_t D_O = 11;
constexpr size_t RAW_G = 12;
constexpr size_t A_LOG = 13;
constexpr size_t DT_BIAS = 14;
constexpr size_t Q_RSTD = 15;
constexpr size_t K_RSTD = 16;
constexpr size_t RANGES = 17;
constexpr size_t ATTR_LAYOUT = 0;
constexpr size_t ATTR_SCALE = 1;
constexpr size_t ATTR_CHUNK_SIZE = 2;
constexpr size_t ATTR_LOWER_BOUND = 3;

uint64_t Fp32Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint64_t>(bits);
}
} // namespace

ge::graphStatus Tiling4ChunkKdaBwdFused(gert::TilingContext *context)
{
    const auto attrs = context->GetAttrs();
    const auto qDesc = context->GetInputDesc(Q);
    if (attrs == nullptr || qDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "q/attrs");
        return ge::GRAPH_FAILED;
    }
    const char *layout = attrs->GetAttrPointer<char>(ATTR_LAYOUT);
    const int64_t chunkSize = *attrs->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE);
    const float lowerBound = *attrs->GetAttrPointer<float>(ATTR_LOWER_BOUND);
    const float scale = static_cast<float>(*attrs->GetAttrPointer<double>(ATTR_SCALE));
    if (layout == nullptr || std::strcmp(layout, "BNSD") != 0 || chunkSize != 32 ||
        !std::isfinite(lowerBound) || lowerBound < -5.0f || lowerBound >= 0.0f) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "layout/chunk_size/lower_bound");
        return ge::GRAPH_FAILED;
    }

    const auto qShape = context->GetInputShape(Q)->GetStorageShape();
    const auto vShape = context->GetInputShape(V)->GetStorageShape();
    if (qShape.GetDimNum() != 4 || qShape.GetDim(0) <= 0 || qShape.GetDim(3) != 128 ||
        qShape != vShape) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "q/v shape");
        return ge::GRAPH_FAILED;
    }
    const uint64_t headNum = static_cast<uint64_t>(qShape.GetDim(1));
    const uint64_t seqLen = static_cast<uint64_t>(qShape.GetDim(2));
    if (headNum == 0 || seqLen == 0) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "H/T");
        return ge::GRAPH_FAILED;
    }
    const auto *ranges = context->GetOptionalInputShape(RANGES);
    const uint64_t batch = qShape.GetDim(0);
    uint64_t sequences = batch;
    if (ranges) {
        const auto &shape = ranges->GetStorageShape();
        if (batch != 1 || shape.GetDimNum() != 1 || shape.GetDim(0) < 3 || shape.GetDim(0) % 3 != 0) {
            return ge::GRAPH_FAILED;
        }
        sequences = shape.GetDim(0) / 3;
    }
    if (sequences > std::numeric_limits<uint32_t>::max() / headNum) return ge::GRAPH_FAILED;
    const uint64_t chunkNum = (seqLen + 31) / 32;
    const auto *rawDesc = context->GetInputDesc(RAW_G);
    if (!rawDesc) return ge::GRAPH_FAILED;
    const bool wide = rawDesc->GetDataType() == ge::DT_FLOAT;
    // DataCopyPad expresses the GM gap between consecutive tokens in bytes.
    const uint32_t rowBytes = 128 * (wide ? sizeof(float) : sizeof(uint16_t));
    if (headNum - 1 > std::numeric_limits<uint32_t>::max() / rowBytes) return ge::GRAPH_FAILED;
    context->SetTilingKey(wide ? 1 : 0);

    auto checkToken = [&](size_t index, int64_t width) {
        const auto shape = context->GetInputShape(index)->GetStorageShape();
        return shape.GetDimNum() == 4 && shape.GetDim(0) == qShape.GetDim(0) &&
               shape.GetDim(1) == qShape.GetDim(1) && shape.GetDim(2) == qShape.GetDim(2) &&
               shape.GetDim(3) == width;
    };
    auto checkGate = [&](size_t index, int64_t width) {
        const auto shape = context->GetInputShape(index)->GetStorageShape();
        return shape.GetDimNum() == 4 && shape.GetDim(0) == qShape.GetDim(0) &&
               shape.GetDim(1) == qShape.GetDim(2) && shape.GetDim(2) == qShape.GetDim(1) &&
               shape.GetDim(3) == width;
    };
    const auto betaShape = context->GetInputShape(BETA)->GetStorageShape();
    if (betaShape.GetDimNum() != 3 || betaShape.GetDim(0) != qShape.GetDim(0) ||
        betaShape.GetDim(1) != qShape.GetDim(1) || betaShape.GetDim(2) != qShape.GetDim(2)) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "beta must be head-major [B,H,T]");
        return ge::GRAPH_FAILED;
    }
    for (size_t index : {Q_RSTD, K_RSTD}) {
        if (context->GetInputShape(index)->GetStorageShape() != betaShape) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "rstd must match beta_eff");
            return ge::GRAPH_FAILED;
        }
    }
    if (!checkToken(K, 128) || !checkToken(G_K, 128)) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "k/gk shape");
        return ge::GRAPH_FAILED;
    }
    for (size_t index : {D_O, RAW_G}) {
        if (!checkGate(index, 128)) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "dO/rawG shape");
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t index : {A_QK, A_KK}) {
        if (!checkToken(index, 32)) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "aqk/akk shape");
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t index : {7, 8, 9}) {
        if (!checkToken(index, 128)) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "qg/kg/vNew shape");
            return ge::GRAPH_FAILED;
        }
    }
    const auto hShape = context->GetInputShape(H)->GetStorageShape();
    if (hShape.GetDimNum() != 4 || (!ranges && static_cast<uint64_t>(hShape.GetDim(0)) != batch * chunkNum) ||
        static_cast<uint64_t>(hShape.GetDim(1)) != headNum || hShape.GetDim(2) != 128 ||
        hShape.GetDim(3) != 128) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "h shape");
        return ge::GRAPH_FAILED;
    }
    const auto aLogShape = context->GetInputShape(A_LOG)->GetStorageShape();
    const auto dtShape = context->GetInputShape(DT_BIAS)->GetStorageShape();
    if (aLogShape.GetDimNum() != 1 || static_cast<uint64_t>(aLogShape.GetDim(0)) != headNum ||
        dtShape.GetDimNum() != 2 || static_cast<uint64_t>(dtShape.GetDim(0)) != headNum ||
        dtShape.GetDim(1) != 128) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "a_log/dt_bias shape");
        return ge::GRAPH_FAILED;
    }

    const uint32_t tasks = sequences * headNum;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t blocks = std::min<uint32_t>(tasks, platform.GetCoreNumAic());
    if (blocks == 0) return ge::GRAPH_FAILED;
    context->SetBlockDim(blocks);
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!workspace) return ge::GRAPH_FAILED;
    // Multi-sequence heads require one partial per AIV (padded dA + 128 dBias).
    const size_t partialBytes = sequences > 1 ? 2 * 144 * sizeof(float) : 0;
    const size_t tailBytes = (ranges || seqLen % 32 != 0) ? 94720 : 0;
    const size_t bytes = size_t(tasks) * (partialBytes + tailBytes);
    workspace[0] = bytes ? platform.GetLibApiWorkSpaceSize() + bytes : 0;

    ChunkKdaBwdFusedTilingData tiling;
    tiling.set_seqLen(seqLen);
    tiling.set_chunkNum(chunkNum);
    tiling.set_headNum(headNum);
    tiling.set_scale(Fp32Bits(scale));
    tiling.set_lowerBound(Fp32Bits(lowerBound));
    tiling.set_taskCount(tasks);
    tiling.set_blockNum(blocks);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4ChunkKdaBwdFused(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaBwdFused)
    .Tiling(Tiling4ChunkKdaBwdFused)
    .TilingParse<ChunkKdaBwdFusedCompileInfo>(TilingPrepare4ChunkKdaBwdFused);
} // namespace optiling
