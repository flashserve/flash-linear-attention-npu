#include "chunk_kda_bwd_finalize_tiling.h"

#include <cmath>
#include <cstring>
#include <register/op_impl_registry.h>
#include "platform/platform_ascendc.h"
#include "chunk_kda_bwd_finalize_arch22.h"

namespace optiling {

namespace {
ge::graphStatus ValidateFinalize(
    gert::TilingContext *context, const ChunkKdaBwdFinalizeTilingContext &ctx,
    KDA::ChunkKdaBwdFinalizeTilingData &shape, bool arch22,
    bool useBetaSigmoid, bool allowNegEigval, const char *outputLayout)
{
    if (allowNegEigval && !useBetaSigmoid) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx.nodeName, "allowNegEigval", "invalid", "allowNegEigval=true requires useBetaSigmoidInKernel=true");

        return ge::GRAPH_FAILED;
    }
    if (!arch22 && useBetaSigmoid) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ctx.nodeName, "use_beta_sigmoid_in_kernel", "true", "A5 finalize: use_beta_sigmoid_in_kernel=true is reserved but not supported");

        return ge::GRAPH_FAILED;
    }
    auto fail = [&]() {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(ctx.nodeName, "layout", "invalid", "invalid finalize shape, dtype, layout or metadata");

        return ge::GRAPH_FAILED;
    };
    const bool variable = shape.isVariable != 0;
    const size_t rank = ctx.q->GetStorageShape().GetDimNum();
    const size_t base = rank == 3 ? 0 : 1;
    if (shape.NV > UINT32_MAX / (128 * sizeof(float)) ||
        static_cast<uint64_t>(shape.B) > INT64_MAX / 128 / sizeof(float) /
            static_cast<uint64_t>(shape.NV) / static_cast<uint64_t>(shape.T)) return fail();
    const bool headMajor = std::strcmp(outputLayout, rank == 3 ? "NTD" : "BNSD") == 0;
    const bool tokenMajor = std::strcmp(outputLayout, rank == 3 ? "TND" : "BSND") == 0;
    if (!headMajor && !tokenMajor) return fail();
    auto tokenShape = [&](const gert::StorageShape *storage, int64_t width, bool tm, int64_t heads = 0) {
        if (!heads) heads = shape.NV;
        if (!storage || storage->GetStorageShape().GetDimNum() != rank) return false;
        const auto &s = storage->GetStorageShape();
        return (base == 0 || s.GetDim(0) == shape.B) &&
            s.GetDim(base) == (tm ? shape.T : heads) &&
            s.GetDim(base + 1) == (tm ? heads : shape.T) && s.GetDim(base + 2) == width;
    };
    auto scalarShape = [&](const gert::StorageShape *storage, bool tm, int64_t heads = 0) {
        if (!heads) heads = shape.NV;
        if (!storage || storage->GetStorageShape().GetDimNum() != rank - 1) return false;
        const auto &s = storage->GetStorageShape();
        return (base == 0 || s.GetDim(0) == shape.B) && s.GetDim(base) == (tm ? shape.T : heads) &&
            s.GetDim(base + 1) == (tm ? heads : shape.T);
    };
    if (!tokenShape(context->GetRequiredInputShape(INPUT_Q), 128, shape.qkTokenMajor, shape.NQ) ||
        !tokenShape(context->GetRequiredInputShape(INPUT_K), 128, shape.qkTokenMajor, shape.NQ) ||
        !tokenShape(context->GetRequiredInputShape(INPUT_V), 128, shape.vTokenMajor)) return fail();
    for (size_t i : {INPUT_GK, INPUT_V_NEW, INPUT_DV_SCAN, INPUT_DQ_RAW}) {
        if (!tokenShape(context->GetRequiredInputShape(i), 128, false)) return fail();
    }
    for (size_t i : {INPUT_AKK, INPUT_D_AQK}) {
        if (!tokenShape(context->GetRequiredInputShape(i), 64, false)) return fail();
    }
    if (!scalarShape(ctx.beta, false) ||
        (ctx.qRstd && (!scalarShape(ctx.qRstd, false, shape.NQ) || !scalarShape(ctx.kRstd, false, shape.NQ)))) return fail();
    if (variable) {
        const auto *cuTensor = context->GetOptionalInputTensor(INPUT_CU_SEQLENS);
        const auto *indicesTensor = context->GetOptionalInputTensor(INPUT_CHUNK_INDICES);
        if (!cuTensor || !indicesTensor ||
            cuTensor->GetDataType() != ge::DT_INT64 || indicesTensor->GetDataType() != ge::DT_INT64) return fail();
        const auto *cu = cuTensor->GetData<int64_t>();
        const auto *indices = indicesTensor->GetData<int64_t>();
        const int64_t sequences = shape.seqNum;
        if (!cu || !indices || cu[0] != 0 || cu[sequences] != shape.T) return fail();
        int64_t task = 0;
        for (int64_t seq = 0; seq < sequences; ++seq) {
            if (cu[seq] < 0 || cu[seq + 1] < cu[seq] || cu[seq + 1] > shape.T) return fail();
            const int64_t count = (cu[seq + 1] - cu[seq] + 64 - 1) / 64;
            for (int64_t chunk = 0; chunk < count; ++chunk, ++task) {
                if (task >= shape.totalChunkNum || indices[2 * task] != seq || indices[2 * task + 1] != chunk) return fail();
            }
        }
        if (task != shape.totalChunkNum) return fail();
    }
    for (size_t i : {INPUT_Q, INPUT_K, INPUT_V, INPUT_AKK, INPUT_V_NEW, INPUT_H, INPUT_DH, INPUT_DV_SCAN}) {
        const auto *d = context->GetInputDesc(i);
        if (!d || d->GetDataType() != ge::DT_BF16) return fail();
    }
    for (size_t i : {INPUT_GK, INPUT_D_AQK, INPUT_DQ_RAW, INPUT_Q_RSTD, INPUT_K_RSTD, INPUT_DT_BIAS}) {
        const auto *d = context->GetOptionalInputDesc(i);
        if (d && d->GetDataType() != ge::DT_FLOAT) return fail();
    }
    const auto betaType = context->GetInputDesc(INPUT_BETA)->GetDataType();
    const auto logType = context->GetInputDesc(INPUT_A_LOG)->GetDataType();
    if ((betaType != ge::DT_FLOAT && (useBetaSigmoid || betaType != ge::DT_BF16)) ||
        logType != ge::DT_FLOAT) return fail();
    if (ctx.useGateInKernel) {
        for (size_t i : {INPUT_RAW_G}) {
            const auto *d = context->GetOptionalInputDesc(i);
            if (!d || (d->GetDataType() != ge::DT_FLOAT && d->GetDataType() != ge::DT_BF16)) return fail();
        }
        const auto *a = context->GetOptionalInputShape(INPUT_A_LOG);
        const auto *bias = context->GetOptionalInputShape(INPUT_DT_BIAS);
        if (!tokenShape(context->GetOptionalInputShape(INPUT_RAW_G), 128, shape.rawTokenMajor) ||
            !a || a->GetStorageShape().GetShapeSize() != shape.NV ||
            (!bias || bias->GetStorageShape().GetShapeSize() != shape.NV * 128)) return fail();
    }
    for (size_t i = 0; i < 3; ++i) {
        if (!tokenShape(context->GetOutputShape(i), 128, tokenMajor, i < 2 ? shape.NQ : shape.NV)) return fail();
    }
    if (!scalarShape(context->GetOutputShape(3), shape.rawTokenMajor || tokenMajor) ||
        !tokenShape(context->GetOutputShape(4), 128, shape.rawTokenMajor || tokenMajor)) return fail();
    const auto qType = context->GetOutputDesc(0)->GetDataType();
    if (qType != ge::DT_BF16 || context->GetOutputDesc(1)->GetDataType() != qType ||
        context->GetOutputDesc(2)->GetDataType() != ge::DT_BF16) return fail();
    const auto dbType = context->GetOutputDesc(3)->GetDataType();
    // Only the A2/A3 total-interface model-layout path separates effective beta
    // storage from original beta gradient dtype. Standalone Finalize is unchanged.
    if (dbType != betaType &&
        !(arch22 && shape.rawTokenMajor && useBetaSigmoid &&
          betaType == ge::DT_FLOAT && dbType == ge::DT_BF16)) return fail();
    if (context->GetOutputDesc(4)->GetDataType() != context->GetInputDesc(INPUT_RAW_G)->GetDataType() ||
        context->GetOutputDesc(5)->GetDataType() != ge::DT_FLOAT ||
        context->GetOutputDesc(6)->GetDataType() != ge::DT_FLOAT) return fail();
    for (size_t i = 0; i < 2; ++i) {
        const auto &input = context->GetRequiredInputShape(INPUT_A_LOG + i)->GetStorageShape();
        const auto &output = context->GetOutputShape(5 + i)->GetStorageShape();
        if (input.GetDimNum() != output.GetDimNum()) return fail();
        for (size_t axis = 0; axis < input.GetDimNum(); ++axis) {
            if (input.GetDim(axis) != output.GetDim(axis)) return fail();
        }
    }
    shape.outputTokenMajor = tokenMajor;
    shape.gateOutputTokenMajor = shape.rawTokenMajor || tokenMajor;
    shape.betaMode = useBetaSigmoid ? (allowNegEigval ? 2 : 1) : 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace


ge::graphStatus Tiling4ChunkKdaBwdFinalize(gert::TilingContext *context)
{
    KDA::ChunkKdaBwdFinalizeTilingData shape{};
    auto *attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const double *scale = attrs->GetAttrPointer<double>(ATTR_SCALE);
    const double *lowerBound = attrs->GetAttrPointer<double>(ATTR_LOWER_BOUND);
    const int64_t *chunkSize = attrs->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE);
    const bool *safeGate = attrs->GetAttrPointer<bool>(ATTR_SAFE_GATE);
    const bool *useGate = attrs->GetAttrPointer<bool>(ATTR_USE_GATE_IN_KERNEL);
    const bool *useExp2 = attrs->GetAttrPointer<bool>(ATTR_USE_EXP2);
    const bool *stateVFirst = attrs->GetAttrPointer<bool>(ATTR_STATE_V_FIRST);
    const bool *useBetaSigmoid = attrs->GetAttrPointer<bool>(ATTR_USE_BETA_SIGMOID);
    const bool *allowNegEigval = attrs->GetAttrPointer<bool>(ATTR_ALLOW_NEG_EIGVAL);
    const char *outputLayout = attrs->GetStr(ATTR_OUTPUT_LAYOUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, useBetaSigmoid);
    OP_CHECK_NULL_WITH_CONTEXT(context, allowNegEigval);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputLayout);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale);
    OP_CHECK_NULL_WITH_CONTEXT(context, lowerBound);
    OP_CHECK_NULL_WITH_CONTEXT(context, chunkSize);
    OP_CHECK_NULL_WITH_CONTEXT(context, safeGate);
    OP_CHECK_NULL_WITH_CONTEXT(context, useGate);
    OP_CHECK_NULL_WITH_CONTEXT(context, useExp2);
    OP_CHECK_NULL_WITH_CONTEXT(context, stateVFirst);
    if (!std::isfinite(static_cast<float>(*scale)) || !std::isfinite(static_cast<float>(*lowerBound)) ||
        *lowerBound < -5.0 || static_cast<float>(*lowerBound) >= 0.0f) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "scale", "invalid", "scale/lower_bound must be finite");

        return ge::GRAPH_FAILED;
    }
    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicCoreNum = static_cast<uint32_t>(platform.GetCoreNumAic());
    const auto *actualQ = context->GetRequiredInputShape(INPUT_Q);
    const auto *actualV = context->GetRequiredInputShape(INPUT_V);
    const bool grouped = actualQ && actualV &&
        actualQ->GetStorageShape().GetShapeSize() != actualV->GetStorageShape().GetShapeSize();
    if (grouped && platform.GetCurNpuArch() == NpuArch::DAV_2201 && aicCoreNum == 0) {
        auto *manager = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (manager != nullptr) aicCoreNum = manager->GetCoreNumAic();
        if (aicCoreNum == 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "AIC core count", "0",
                "GVA requires a valid platform AIC count; single-core fallback is not permitted");
            return ge::GRAPH_FAILED;
        }
        OP_LOGW(context->GetNodeName(), "GVA platform manager resolved AIC core count=%u", aicCoreNum);
    }
    if (aicCoreNum == 0) {
        // The A5 aclnn direct-launch context may omit platform info.  This
        // checkpoint is A5-only and must still expose all 28 physical AICs.
        aicCoreNum = platform.GetCurNpuArch() == NpuArch::DAV_3510 ? 28U : 1U;
        OP_LOGW(context->GetNodeName(),
                "platform info did not report AIC count; fallback to %u", aicCoreNum);
    }
    const char *modelLayout = attrs->GetStr(10);
    const bool mixed = modelLayout && modelLayout[0];
    const bool modelTm = mixed && (std::strcmp(modelLayout,"BSND") == 0 || std::strcmp(modelLayout,"TND") == 0);
    if (mixed && !modelTm && std::strcmp(modelLayout,"BNSD") && std::strcmp(modelLayout,"NTD")) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "model_layout", modelLayout, "BSND/BNSD/TND/NTD, or empty for standalone Finalize");
        return ge::GRAPH_FAILED;
    }
    ChunkKdaBwdFinalizeTilingContext ctx{
        context->GetNodeName(),
        context->GetRequiredInputShape(mixed ? INPUT_GK : INPUT_Q),
        context->GetRequiredInputShape(mixed ? INPUT_GK : INPUT_K),
        context->GetRequiredInputShape(mixed ? INPUT_GK : INPUT_V),
        context->GetRequiredInputShape(INPUT_GK),
        context->GetRequiredInputShape(INPUT_BETA),
        context->GetRequiredInputShape(INPUT_AKK),
        context->GetRequiredInputShape(INPUT_H),
        context->GetRequiredInputShape(INPUT_DH),
        context->GetRequiredInputShape(INPUT_DV_SCAN),
        context->GetOptionalInputShape(INPUT_Q_RSTD),
        context->GetOptionalInputShape(INPUT_K_RSTD),
        context->GetOptionalInputShape(INPUT_CU_SEQLENS),
        context->GetOptionalInputShape(INPUT_CHUNK_INDICES),
        *scale, *lowerBound, *chunkSize, *safeGate, *useGate, *useExp2, *stateVFirst,
        aicCoreNum,
        static_cast<size_t>(platform.GetLibApiWorkSpaceSize())};
    auto fail = [&]() { return ge::GRAPH_FAILED; };
    // Check dimensions before the shared shape processor multiplies them.
    if (!ctx.k || !ctx.h) return fail();
    const auto &kShape = ctx.k->GetStorageShape();
    const auto &hShape = ctx.h->GetStorageShape();
    uint64_t elements = 1;
    for (size_t i = 0; i < kShape.GetDimNum(); ++i) {
        const auto dim = kShape.GetDim(i);
        if (dim <= 0 || static_cast<uint64_t>(dim) > (INT64_MAX - 512) / 4U / elements) return fail();
        elements *= static_cast<uint64_t>(dim);
    }
    elements = 1;
    for (size_t i = 0; i < hShape.GetDimNum(); ++i) {
        const auto dim = hShape.GetDim(i);
        if (dim <= 0 || static_cast<uint64_t>(dim) > (INT64_MAX - 512) / 4U / elements) return fail();
        elements *= static_cast<uint64_t>(dim);
    }
    ChunkKdaBwdFinalizeTilingProcessor processor(ctx, shape);
    if (processor.Process() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (mixed) {
        const auto &qActual = context->GetRequiredInputShape(INPUT_Q)->GetStorageShape();
        const auto &kActual = context->GetRequiredInputShape(INPUT_K)->GetStorageShape();
        const size_t headAxis = qActual.GetDimNum() - (modelTm && !ctx.qRstd ? 2 : 3);
        if (qActual.GetDimNum() != kActual.GetDimNum()) return fail();
        shape.NQ = qActual.GetDim(headAxis);
        if (shape.NQ <= 0 || kActual.GetDim(headAxis) != shape.NQ ||
            shape.NV % shape.NQ || shape.NV / shape.NQ > 16) return fail();
    }
    shape.qkTokenMajor = modelTm && !ctx.qRstd;
    shape.vTokenMajor = modelTm;
    shape.rawTokenMajor = mixed;
    const auto npuArch = platform.GetCurNpuArch();
    OP_CHECK_IF(npuArch != NpuArch::DAV_2201 && npuArch != NpuArch::DAV_3510,
                OP_LOGE(context->GetNodeName(),
                        "ChunkKdaBwdFinalize requires NpuArch::DAV_2201 or DAV_3510."),
                return ge::GRAPH_FAILED);
    const bool arch22 = npuArch == NpuArch::DAV_2201;
    if (ValidateFinalize(context, ctx, shape, arch22, *useBetaSigmoid,
                         *allowNegEigval, outputLayout) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (arch22) return TilingFinalizeArch22(context, ctx, shape);
    // A5 retains its original ABI; GVA has an architecture-specific implementation.
    if (shape.NQ != shape.NV) return fail();
    auto *tiling = context->GetTilingData<KDA::ChunkKdaBwdFinalizeTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = shape;
    auto *rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    rawTiling->SetDataSize(sizeof(KDA::ChunkKdaBwdFinalizeTilingData) + 8);
    context->SetTilingKey(processor.GetTilingKey());
    context->SetBlockDim(processor.GetBlockDim());
    context->GetWorkspaceSizes(1)[0] = processor.GetWorkspaceSize();
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForChunkKdaBwdFinalize(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaBwdFinalize)
    .Tiling(Tiling4ChunkKdaBwdFinalize)
    .TilingParse<ChunkKdaBwdFinalizeCompileInfo>(TilingPrepareForChunkKdaBwdFinalize);

} // namespace optiling
