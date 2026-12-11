#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_TILING_ARCH22_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_TILING_ARCH22_H

#include <cstring>

#include "../op_tiling/chunk_gated_delta_rule_bwd_finalize_tiling.h"
#include "chunk_gated_delta_rule_bwd_finalize_validation_arch22.h"
#include "../../op_kernel/arch22/chunk_gated_delta_rule_bwd_finalize_workspace.h"

#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include <register/op_impl_registry.h>
#include "platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"
#include <string>

namespace optiling {
namespace {
namespace gdn_finalize_arch22 {

using namespace GDN;
using GDN::FinalizeArch22::g_tilingDeclareParams;
using GDN::FinalizeHostArch22::ShapeString;

constexpr const char *OP_NAME = "ChunkGatedDeltaRuleBwdFinalize";

// A2/A3 的 shape、属性、调度和 workspace 检查不进入 A5 基线路径。
enum InputIndex : size_t {
    INPUT_Q_IDX = 0,
    INPUT_K_IDX,
    INPUT_V_IDX,
    INPUT_V_NEW_IDX,
    INPUT_DO_IDX,
    INPUT_DU_IDX,
    INPUT_G_IDX,
    INPUT_BETA_IDX,
    INPUT_H_IDX,
    INPUT_DH_IDX,
    INPUT_A_IDX,
    INPUT_Q_RSTD_IDX,
    INPUT_K_RSTD_IDX,
    INPUT_BETA_RAW_IDX,
    INPUT_CU_SEQLENS_IDX,
    INPUT_CHUNK_INDICES_IDX,
};

constexpr int64_t CHUNK_SIZE_64 = 64;
constexpr int64_t CHUNK_SIZE_128 = 128;
constexpr int64_t K_SIZE_128 = 128;
constexpr int64_t V_SIZE_128 = 128;
constexpr int64_t V_SIZE_256 = 256;
int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

bool FitsProduct(std::initializer_list<int64_t> values)
{
    int64_t product = 1;
    for (int64_t value : values) {
        if (value <= 0 || product > std::numeric_limits<int64_t>::max() / value) {
            return false;
        }
        product *= value;
    }
    return true;
}

int DTypeKey(ge::DataType dtype)
{
    if (dtype == ge::DT_BF16) {
        return TPL_BF16;
    }
    if (dtype == ge::DT_FLOAT16) {
        return TPL_FP16;
    }
    if (dtype == ge::DT_FLOAT) {
        return TPL_FP32;
    }
    return -1;
}

bool CheckRank(const gert::StorageShape *shape, size_t rank)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == rank;
}

std::string ShapeString(std::initializer_list<int64_t> dimensions)
{
    std::ostringstream stream;
    stream << "[";
    size_t index = 0;
    for (const int64_t dimension : dimensions) {
        stream << (index++ == 0 ? "" : ", ") << dimension;
    }
    stream << "]";
    return stream.str();
}

ge::graphStatus ValidateShape(gert::TilingContext *, const char *parameter,
                              const gert::Shape &actual, std::initializer_list<int64_t> expected, size_t inputIndex)
{
    size_t index = 0;
    bool matches = actual.GetDimNum() == expected.size();
    if (matches) {
        for (const int64_t dimension : expected) {
            matches = matches && actual.GetDim(index++) == dimension;
        }
    }
    if (!matches) {
        const std::string actualShape = std::string(parameter) + "=" + ShapeString(actual);
        const std::string expectedShape = ShapeString(expected);
        OP_LOGE_FOR_INVALID_SHAPE(OP_NAME, parameter, actualShape.c_str(), expectedShape.c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateShapes(gert::TilingContext *context,
                               GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData &tiling,
                               bool stateVFirst, int64_t inputLayout)
{
    // 先检查真实输入 rank，再提取 shape；错误报告保留具体参数和 actual/expected。
    const gert::StorageShape *shapes[] = {
        context->GetRequiredInputShape(INPUT_Q_IDX), context->GetRequiredInputShape(INPUT_K_IDX),
        context->GetRequiredInputShape(INPUT_V_IDX), context->GetRequiredInputShape(INPUT_V_NEW_IDX),
        context->GetRequiredInputShape(INPUT_DO_IDX), context->GetRequiredInputShape(INPUT_DU_IDX),
        context->GetRequiredInputShape(INPUT_G_IDX), context->GetRequiredInputShape(INPUT_BETA_IDX),
        context->GetRequiredInputShape(INPUT_H_IDX), context->GetRequiredInputShape(INPUT_DH_IDX),
        context->GetRequiredInputShape(INPUT_A_IDX)};
    const char *names[] = {"q", "k", "v", "v_new", "do", "du", "g", "beta", "h", "dh", "a"};
    const size_t ranks[] = {4, 4, 4, 4, 4, 4, 3, 3, 5, 5, 4};
    for (size_t index = 0; index < 11; ++index) {
        if (!CheckRank(shapes[index], ranks[index])) {
            const std::string actual = shapes[index] == nullptr ? "absent" :
                std::to_string(shapes[index]->GetStorageShape().GetDimNum());
            const std::string expected = std::to_string(ranks[index]);
            OP_LOGE_FOR_INVALID_SHAPESIZE(OP_NAME, names[index], actual.c_str(), expected.c_str());
            return ge::GRAPH_FAILED;
        }
    }
    const gert::Shape &q = shapes[INPUT_Q_IDX]->GetStorageShape();
    const gert::Shape &v = shapes[INPUT_V_IDX]->GetStorageShape();
    const gert::Shape &a = shapes[INPUT_A_IDX]->GetStorageShape();
    const gert::Shape &h = shapes[INPUT_H_IDX]->GetStorageShape();
    tiling.B = q.GetDim(0);
    tiling.HK = (inputLayout == GDN::FinalizeLayout::BSND) ? q.GetDim(2) : q.GetDim(1);
    tiling.T = (inputLayout == GDN::FinalizeLayout::BSND) ? q.GetDim(1) : q.GetDim(2);
    tiling.K = q.GetDim(3);
    tiling.HV = (inputLayout == GDN::FinalizeLayout::BSND) ? v.GetDim(2) : v.GetDim(1);
    tiling.V = v.GetDim(3);
    tiling.chunkSize = a.GetDim(3);
    if (tiling.B <= 0 || tiling.HK <= 0 || tiling.HV <= 0 || tiling.T <= 0) {
        const std::string actual = ShapeString({tiling.B, tiling.HK, tiling.HV, tiling.T});
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "B/HK/HV/T", actual.c_str(), "all dimensions > 0");
        return ge::GRAPH_FAILED;
    }
    if (tiling.K != K_SIZE_128 || (tiling.V != V_SIZE_128 && tiling.V != V_SIZE_256)) {
        const std::string actual = ShapeString({tiling.K, tiling.V});
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "K/V", actual.c_str(), "K=128; V=128 or 256");
        return ge::GRAPH_FAILED;
    }
    if (tiling.chunkSize != CHUNK_SIZE_64 && tiling.chunkSize != CHUNK_SIZE_128) {
        const std::string actual = "a.BT=" + std::to_string(tiling.chunkSize);
        OP_LOGE_FOR_INVALID_SHAPE(OP_NAME, "a.BT", actual.c_str(), "64 or 128 on A2/A3");
        return ge::GRAPH_FAILED;
    }
    if (tiling.HV % tiling.HK != 0) {
        const std::string actual = ShapeString({tiling.HV, tiling.HK});
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "HV/HK", actual.c_str(), "HV % HK == 0");
        return ge::GRAPH_FAILED;
    }
    tiling.headRatio = tiling.HV / tiling.HK;
    if (tiling.headRatio < 1) {
        const std::string actual = std::to_string(tiling.headRatio);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "HV/HK", actual.c_str(), "HV/HK must be >= 1");
        return ge::GRAPH_FAILED;
    }
    if (!FitsProduct({tiling.B, tiling.HV, tiling.T, std::max({tiling.K, tiling.V, tiling.chunkSize}), 128})) {
        const std::string actual = ShapeString({tiling.B, tiling.HV, tiling.T,
                                               std::max({tiling.K, tiling.V, tiling.chunkSize}), 128});
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "B/HV/T/max(K,V,BT)/128", actual.c_str(), "positive factors with product <= INT64_MAX for A2/A3 address arithmetic");
        return ge::GRAPH_FAILED;
    }
    if (ValidateShape(context, "k.shape", shapes[INPUT_K_IDX]->GetStorageShape(),
                      (inputLayout == GDN::FinalizeLayout::BSND) ? std::initializer_list<int64_t>{tiling.B, tiling.T, tiling.HK, tiling.K}
                                        : std::initializer_list<int64_t>{tiling.B, tiling.HK, tiling.T, tiling.K},
                      INPUT_K_IDX) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateShape(context, "v.shape", shapes[INPUT_V_IDX]->GetStorageShape(),
                      (inputLayout == GDN::FinalizeLayout::BSND) ? std::initializer_list<int64_t>{tiling.B, tiling.T, tiling.HV, tiling.V}
                                        : std::initializer_list<int64_t>{tiling.B, tiling.HV, tiling.T, tiling.V},
                      INPUT_V_IDX) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    for (const size_t index : {INPUT_V_NEW_IDX, INPUT_DO_IDX, INPUT_DU_IDX}) {
        if (ValidateShape(context, (std::string(names[index]) + ".shape").c_str(),
                          shapes[index]->GetStorageShape(), {tiling.B, tiling.HV, tiling.T, tiling.V}, index) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    const size_t gateIndices[] = {INPUT_G_IDX, INPUT_BETA_IDX};
    for (const size_t index : gateIndices) {
        if (ValidateShape(context, (std::string(names[index]) + ".shape").c_str(),
                          shapes[index]->GetStorageShape(), {tiling.B, tiling.HV, tiling.T}, index)
                != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    if (ValidateShape(context, "a.shape", a, {tiling.B, tiling.HV, tiling.T, tiling.chunkSize}, INPUT_A_IDX) !=
            ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const int64_t stateDim3 = stateVFirst ? tiling.V : tiling.K;
    const int64_t stateDim4 = stateVFirst ? tiling.K : tiling.V;
    const size_t stateIndices[] = {INPUT_H_IDX, INPUT_DH_IDX};
    for (const size_t index : stateIndices) {
        if (ValidateShape(context, (std::string(names[index]) + ".shape (state_v_first=" +
                                   (stateVFirst ? "true)" : "false)")).c_str(),
                          shapes[index]->GetStorageShape(),
                          {tiling.B, h.GetDim(1), tiling.HV, stateDim3, stateDim4}, index) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}


ge::graphStatus Tiling(gert::TilingContext *context,
                       const platform_ascendc::PlatformAscendC &platform)
{
    auto *tiling = context->GetTilingData<GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool *stateVFirst = attrs->GetAttrPointer<bool>(5);
    const bool stateVFirstValue = stateVFirst == nullptr ? false : *stateVFirst;
    const char *qkvLayout = attrs->GetStr(7);
    if (qkvLayout == nullptr) {
        qkvLayout = "BNSD";
    }
    if (std::strcmp(qkvLayout, "BNSD") != 0 && std::strcmp(qkvLayout, "BSND") != 0 &&
                    std::strcmp(qkvLayout, "NTD") != 0 && std::strcmp(qkvLayout, "TND") != 0) {
        OP_LOGE_WITH_INVALID_ATTR(context->GetNodeName(), "layout", qkvLayout, "BNSD, BSND, NTD or TND");
        return ge::GRAPH_FAILED;
    }
    const int64_t layoutValue =
        (std::strcmp(qkvLayout, "BSND") == 0 || std::strcmp(qkvLayout, "TND") == 0)
            ? GDN::FinalizeLayout::BSND : GDN::FinalizeLayout::BNSD;
    tiling->layout = layoutValue;
    if (ValidateShapes(context, *tiling, stateVFirstValue, layoutValue) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const double *scale = attrs->GetAttrPointer<double>(0);
    const int64_t *chunkSize = attrs->GetAttrPointer<int64_t>(1);
    const bool *useL2Norm = attrs->GetAttrPointer<bool>(2);
    const bool *useBetaSigmoid = attrs->GetAttrPointer<bool>(3);
    const bool *useGate = attrs->GetAttrPointer<bool>(4);
    const bool *useExp2 = attrs->GetAttrPointer<bool>(6);
    const bool useL2NormValue = useL2Norm == nullptr ? false : *useL2Norm;
    const bool useBetaSigmoidValue = useBetaSigmoid == nullptr ? false : *useBetaSigmoid;
    const bool useGateValue = useGate == nullptr ? false : *useGate;
    const bool useExp2Value = useExp2 == nullptr ? true : *useExp2;
    const int64_t actualChunkSize = chunkSize == nullptr ? tiling->chunkSize : *chunkSize;
    if (actualChunkSize != tiling->chunkSize) {
        const std::string actual = std::to_string(actualChunkSize);
        const std::string expected = "a.BT=" + std::to_string(tiling->chunkSize);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "chunkSize", actual.c_str(), expected.c_str());
        return ge::GRAPH_FAILED;
    }
    if (scale != nullptr && (!std::isfinite(*scale) || !std::isfinite(static_cast<float>(*scale)))) {
        const std::string actual = std::to_string(*scale);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "scale", actual.c_str(), "finite after conversion to FP32");
        return ge::GRAPH_FAILED;
    }
    if (useGateValue) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "use_gate_in_kernel", "true", "false on A2/A3");
        return ge::GRAPH_FAILED;
    }
    const auto cuShape = context->GetOptionalInputShape(INPUT_CU_SEQLENS_IDX);
    const auto chunkIndicesShape = context->GetOptionalInputShape(INPUT_CHUNK_INDICES_IDX);
    if ((cuShape == nullptr) != (chunkIndicesShape == nullptr)) {
        const std::string actual = std::string(cuShape == nullptr ? "absent/" : "present/") +
            (chunkIndicesShape == nullptr ? "absent" : "present");
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "cu_seqlens/chunk_indices", actual.c_str(), "both present or both absent");
        return ge::GRAPH_FAILED;
    }
    tiling->isVariable = cuShape != nullptr ? 1 : 0;
    if (tiling->isVariable != 0) {
        if (tiling->B != 1) {
            const std::string actual = "B=" + std::to_string(tiling->B);
            OP_LOGE_FOR_INVALID_SHAPE(OP_NAME, "B", actual.c_str(), "1 in varlen mode");
            return ge::GRAPH_FAILED;
        }
        const gert::StorageShape *metadataShapes[] = {cuShape, chunkIndicesShape};
        for (size_t index = 0; index < 2; ++index) {
            if (!CheckRank(metadataShapes[index], 1)) {
                const std::string actual = std::to_string(metadataShapes[index]->GetStorageShape().GetDimNum());
                OP_LOGE_FOR_INVALID_SHAPESIZE(OP_NAME, index == 0 ? "cu_seqlens" : "chunk_indices", actual.c_str(), "1");
                return ge::GRAPH_FAILED;
            }
        }
        const gert::Shape &cu = cuShape->GetStorageShape();
        const gert::Shape &chunks = chunkIndicesShape->GetStorageShape();
        // aclIntArray 转成的 chunk_indices 是一维扁平数组，按
        // [seqIdx0, chunkIdx0, seqIdx1, chunkIdx1, ...] 两两分组。
        if (cu.GetDim(0) < 2 || chunks.GetDim(0) <= 0 || chunks.GetDim(0) % 2 != 0) {
            const std::string actual = ShapeString({cu.GetDim(0), chunks.GetDim(0)});
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "cu_seqlens.size/chunk_indices.size", actual.c_str(), "cu_seqlens.size >= 2; positive even chunk_indices.size");
            return ge::GRAPH_FAILED;
        }
        tiling->seqNum = cu.GetDim(0) - 1;
        tiling->totalChunkNum = chunks.GetDim(0) / 2;
        tiling->chunkNumForT = 0;
    } else {
        const uint64_t lastStart = static_cast<uint64_t>((tiling->T - 1) / tiling->chunkSize * tiling->chunkSize);
        if (!GDN::FinalizeHostArch22::ChunkEndFitsUint32(lastStart, static_cast<uint64_t>(tiling->chunkSize))) {
            const std::string actual = "T=" + std::to_string(tiling->T) +
                ", last chunk start=" + std::to_string(lastStart) + ", BT=" + std::to_string(tiling->chunkSize);
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "T/BT", actual.c_str(), "last chunk start + BT <= UINT32_MAX on A2/A3");
            return ge::GRAPH_FAILED;
        }
        tiling->seqNum = tiling->B;
        tiling->chunkNumForT = CeilDiv(tiling->T, tiling->chunkSize);
        tiling->totalChunkNum = tiling->B * tiling->chunkNumForT;
    }
    const auto hShape = context->GetRequiredInputShape(INPUT_H_IDX);
    if (hShape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "h");
        return ge::GRAPH_FAILED;
    }
    const int64_t stateChunkNum = tiling->isVariable != 0 ? tiling->totalChunkNum : tiling->chunkNumForT;
    if (hShape->GetStorageShape().GetDim(1) != stateChunkNum) {
        const std::string actual = "h/dh.NT=" + std::to_string(hShape->GetStorageShape().GetDim(1));
        const std::string expected = "chunk schedule NT=" + std::to_string(stateChunkNum);
        OP_LOGE_FOR_INVALID_SHAPE(OP_NAME, "h", actual.c_str(), expected.c_str());
        return ge::GRAPH_FAILED;
    }
    if (std::max({tiling->B, tiling->HK, tiling->HV, tiling->T, tiling->totalChunkNum, tiling->seqNum}) >
            static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        const std::string actual = ShapeString({tiling->B, tiling->HK, tiling->HV, tiling->T,
                                               tiling->totalChunkNum, tiling->seqNum});
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "B/HK/HV/T/totalChunkNum/seq_num", actual.c_str(), "each dimension <= UINT32_MAX on A2/A3");
        return ge::GRAPH_FAILED;
    }

    const uint32_t aicCoreNum = std::max<uint32_t>(1, platform.GetCoreNumAic());
    // A2 单次混合 kernel 中处理完整 chunk；HK/HV 归约不跨逻辑任务。
    tiling->taskGroupSize = 1;
    tiling->headGroupNum = 1;
    tiling->taskNum = tiling->totalChunkNum;

    const auto qDesc = context->GetInputDesc(INPUT_Q_IDX);
    const auto kDesc = context->GetInputDesc(INPUT_K_IDX);
    const auto vDesc = context->GetInputDesc(INPUT_V_IDX);
    const auto gDesc = context->GetInputDesc(INPUT_G_IDX);
    const auto betaDesc = context->GetInputDesc(INPUT_BETA_IDX);
    const auto vNewDesc = context->GetInputDesc(INPUT_V_NEW_IDX);
    const auto dODesc = context->GetInputDesc(INPUT_DO_IDX);
    const auto duDesc = context->GetInputDesc(INPUT_DU_IDX);
    const auto hDesc = context->GetInputDesc(INPUT_H_IDX);
    const auto dhDesc = context->GetInputDesc(INPUT_DH_IDX);
    const auto aDesc = context->GetInputDesc(INPUT_A_IDX);
    if (qDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "q");
        return ge::GRAPH_FAILED;
    }
    if (kDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "k");
        return ge::GRAPH_FAILED;
    }
    if (vDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "v");
        return ge::GRAPH_FAILED;
    }
    if (gDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "g");
        return ge::GRAPH_FAILED;
    }
    if (betaDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "beta");
        return ge::GRAPH_FAILED;
    }
    if (vNewDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "v_new");
        return ge::GRAPH_FAILED;
    }
    if (dODesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "dO");
        return ge::GRAPH_FAILED;
    }
    if (duDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "du");
        return ge::GRAPH_FAILED;
    }
    if (hDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "h");
        return ge::GRAPH_FAILED;
    }
    if (dhDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "dh");
        return ge::GRAPH_FAILED;
    }
    if (aDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "a");
        return ge::GRAPH_FAILED;
    }
    const int qKey = DTypeKey(qDesc->GetDataType());
    const int gKey = DTypeKey(gDesc->GetDataType());
    const bool fp32 = qKey == TPL_FP32;
    if (qKey != TPL_BF16 && ((qKey != TPL_FP16 && !fp32) || gKey != TPL_FP32 ||
        tiling->V != V_SIZE_128 || tiling->chunkSize != CHUNK_SIZE_64 ||
        ((fp32 || useL2NormValue || useBetaSigmoidValue) && useExp2Value) || stateVFirstValue)) {
        OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, "q", "FP16/FP32", "C64/V128 with FP32 gate and K-first state");
        return ge::GRAPH_FAILED;
    }
    decltype(qDesc) mainDescs[] = {qDesc, kDesc, vDesc, vNewDesc, dODesc, duDesc,
                                                      hDesc, dhDesc, aDesc};
    const char *mainNames[] = {"q", "k", "v", "v_new", "do", "du", "h", "dh", "a"};
    for (size_t index = 0; index < 9; ++index) {
        if (mainDescs[index]->GetDataType() != qDesc->GetDataType()) {
            OP_LOGE_FOR_INVALID_DTYPE(
                OP_NAME, mainNames[index],
                ge::TypeUtils::DataTypeToSerialString(mainDescs[index]->GetDataType()).c_str(),
                "same dtype as q");
            return ge::GRAPH_FAILED;
        }
    }
    if (gKey != TPL_BF16 && gKey != TPL_FP32) {
        OP_LOGE_FOR_INVALID_DTYPE(
            OP_NAME, "g",
            ge::TypeUtils::DataTypeToSerialString(gDesc->GetDataType()).c_str(),
            "BF16 or FP32");
        return ge::GRAPH_FAILED;
    }
    if (gDesc->GetDataType() != betaDesc->GetDataType()) {
        const std::string actual = ge::TypeUtils::DataTypeToSerialString(betaDesc->GetDataType());
        const std::string expected = std::string("same as g (") +
            ge::TypeUtils::DataTypeToSerialString(gDesc->GetDataType()) + ")";
        OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, "beta", actual.c_str(), expected.c_str());
        return ge::GRAPH_FAILED;
    }

    // 可选输入按实际启用的 Stage 15/Stage 12 功能校验。
    const auto qRstdShape = context->GetOptionalInputShape(INPUT_Q_RSTD_IDX);
    const auto kRstdShape = context->GetOptionalInputShape(INPUT_K_RSTD_IDX);
    const auto betaRawShape = context->GetOptionalInputShape(INPUT_BETA_RAW_IDX);
    const auto qRstdDesc = context->GetOptionalInputDesc(INPUT_Q_RSTD_IDX);
    const auto kRstdDesc = context->GetOptionalInputDesc(INPUT_K_RSTD_IDX);
    const auto betaRawDesc = context->GetOptionalInputDesc(INPUT_BETA_RAW_IDX);
    if (useL2NormValue) {
        const gert::StorageShape *rstdShapes[] = {qRstdShape, kRstdShape};
        decltype(qRstdDesc) rstdDescs[] = {qRstdDesc, kRstdDesc};
        const char *rstdNames[] = {"q_rstd", "k_rstd"};
        for (size_t index = 0; index < 2; ++index) {
            if (rstdShapes[index] == nullptr || rstdDescs[index] == nullptr) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, rstdNames[index], "absent shape or descriptor", "present when use_qk_l2_norm_in_kernel=true");
                return ge::GRAPH_FAILED;
            }
            if (ValidateShape(context, rstdNames[index], rstdShapes[index]->GetStorageShape(),
                              {tiling->B, tiling->HK, tiling->T}, INPUT_Q_RSTD_IDX + index) != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
            if (rstdDescs[index]->GetDataType() != ge::DT_FLOAT) {
                const std::string actual = ge::TypeUtils::DataTypeToSerialString(rstdDescs[index]->GetDataType());
                OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, rstdNames[index], actual.c_str(), "FP32");
                return ge::GRAPH_FAILED;
            }
        }
    }
    if (useBetaSigmoidValue) {
        if (betaRawShape == nullptr || betaRawDesc == nullptr) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "beta_raw", "absent shape or descriptor", "present when use_beta_sigmoid_in_kernel=true");
            return ge::GRAPH_FAILED;
        }
        if (ValidateShape(context, "beta_raw.shape", betaRawShape->GetStorageShape(),
                          {tiling->B, tiling->HV, tiling->T}, INPUT_BETA_RAW_IDX) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (betaRawDesc->GetDataType() != betaDesc->GetDataType()) {
            const std::string actual = ge::TypeUtils::DataTypeToSerialString(betaRawDesc->GetDataType());
            const std::string expected = std::string("same as beta (") +
                ge::TypeUtils::DataTypeToSerialString(betaDesc->GetDataType()) + ")";
            OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, "beta_raw", actual.c_str(), expected.c_str());
            return ge::GRAPH_FAILED;
        }
    }

    tiling->scale = scale == nullptr ? 1.0f : static_cast<float>(*scale);
    tiling->stateVFirst = stateVFirstValue ? 1 : 0;

    const uint32_t blockDim = std::max<uint32_t>(1, std::min<uint64_t>(aicCoreNum, tiling->taskNum));
    const int64_t maxDimension = std::max({tiling->K, tiling->V, tiling->chunkSize});
    if (!FitsProduct({tiling->totalChunkNum, tiling->HV, tiling->K, tiling->V, 128}) ||
        !FitsProduct({blockDim, tiling->HV, tiling->chunkSize, maxDimension, 256})) {
        const std::string actual =
            "state=" + ShapeString({tiling->totalChunkNum, tiling->HV, tiling->K, tiling->V, 128}) +
            ", workspace=" + ShapeString({blockDim, tiling->HV, tiling->chunkSize, maxDimension, 256});
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "state/workspace factors", actual.c_str(), "positive factors with product <= INT64_MAX on A2/A3");
        return ge::GRAPH_FAILED;
    }
    const auto elementBytes = fp32 ? sizeof(float) : sizeof(uint16_t);
    const GDN::A2FinalizeWorkspaceLayout layout(*tiling, blockDim, gKey == TPL_FP32, elementBytes);
    const uint64_t systemWorkspace = platform.GetLibApiWorkSpaceSize();
    if (layout.totalBytes > std::numeric_limits<size_t>::max() - systemWorkspace) {
        const std::string actual = "operator=" + std::to_string(layout.totalBytes) +
            ", system=" + std::to_string(systemWorkspace);
        const std::string expected =
            "operator + system <= SIZE_MAX=" + std::to_string(std::numeric_limits<size_t>::max());
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, "workspace bytes", actual.c_str(), expected.c_str());
        return ge::GRAPH_FAILED;
    }
    context->GetWorkspaceSizes(1)[0] = systemWorkspace + layout.totalBytes;
    const bool enableMhaOwner = qKey == TPL_BF16 && tiling->K == K_SIZE_128 &&
        tiling->chunkSize == CHUNK_SIZE_64 && tiling->V == V_SIZE_128 && tiling->HK == tiling->HV;
    const uint64_t actualTilingKey = GET_TPL_TILING_KEY(
        static_cast<uint64_t>(qKey), static_cast<uint64_t>(gKey),
        static_cast<uint64_t>(useL2NormValue), static_cast<uint64_t>(useBetaSigmoidValue),
        static_cast<uint64_t>(useExp2Value), static_cast<uint64_t>(enableMhaOwner));
    context->SetTilingKey(actualTilingKey);
    OP_LOGD(context->GetNodeName(),
            "GDN_FINALIZE_ARCH22_TILING actualKey=%" PRIu64 " owner=%u gKey=%d norm=%u sigmoid=%u exp2=%u",
            actualTilingKey, static_cast<unsigned>(enableMhaOwner), gKey,
            static_cast<unsigned>(useL2NormValue), static_cast<unsigned>(useBetaSigmoidValue),
            static_cast<unsigned>(useExp2Value));
    context->SetBlockDim(blockDim);
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

} // namespace gdn_finalize_arch22
} // namespace
} // namespace optiling

#endif
