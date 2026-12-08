/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "op_common/log/log.h"
#include "chunk_gated_delta_rule_fwd_sparse_tiling.h"
#include "../../../../op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_arch35_struct.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"
#include "securec.h"
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <string>

namespace optiling {
namespace {
constexpr const char *OP_NAME = "ChunkGatedDeltaRuleFwd";
template <typename Attrs>
bool SparseBool(const Attrs *attrs, size_t index)
{
    const bool *value = attrs->template GetAttrPointer<bool>(index);
    return value != nullptr && *value;
}

bool SparseShape(const gert::StorageShape *shape, std::initializer_list<int64_t> dims)
{
    if (shape == nullptr) {
        return false;
    }
    const auto matches = [&dims](const gert::Shape &candidate) {
        if (candidate.GetDimNum() != dims.size()) {
            return false;
        }
        size_t index = 0;
        for (int64_t dim : dims) {
            if (candidate.GetDim(index++) != dim) {
                return false;
            }
        }
        return true;
    };
    return matches(shape->GetStorageShape()) || matches(shape->GetOriginShape());
}

int64_t SparseNumel(std::initializer_list<int64_t> dims)
{
    int64_t numel = 1;
    for (int64_t dim : dims) {
        numel *= dim;
    }
    return numel;
}

bool SparseShapeTolerant(const gert::StorageShape *shape, std::initializer_list<int64_t> dims)
{
    if (SparseShape(shape, dims)) {
        return true;
    }
    if (shape == nullptr) {
        return false;
    }
    const gert::Shape &storage = shape->GetStorageShape();
    return storage.GetDimNum() == 1 && storage.GetDim(0) == SparseNumel(dims);
}
} // namespace

ge::graphStatus TilingForChunkGatedDeltaRuleFwdSparse(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "context"),
                return ge::GRAPH_FAILED);
    const auto *attrs = context->GetAttrs();
    const auto *q = context->GetOptionalInputShape(0);
    const auto *v = context->GetOptionalInputShape(2);
    OP_CHECK_IF(attrs == nullptr || q == nullptr || v == nullptr ||
                    q->GetStorageShape().GetDimNum() != 4 || v->GetStorageShape().GetDimNum() != 4,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "attrs,q,v", "Sparse key64 requires attrs and rank-4 q/v."),
                return ge::GRAPH_FAILED);
    const auto &qs = q->GetStorageShape();
    const int64_t batch = qs.GetDim(0);
    const int64_t hk = qs.GetDim(1);
    const int64_t tokens = qs.GetDim(2);
    const int64_t hv = v->GetStorageShape().GetDim(1);
    const int64_t *chunkSize = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_IF(batch <= 0 || hk <= 0 || hv <= 0 || tokens <= 0 || hk > hv || hv % hk != 0 ||
                    hv / hk > 4 || qs.GetDim(3) != 128 || chunkSize == nullptr || *chunkSize != 64,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "B,Hk,Hv,T,K,chunkSize", "invalid dimension/head-ratio/chunk combination",
                    "Sparse key64 requires B/Hk/Hv/T>0, Hv/Hk<=4, K=V=128, chunk=64."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SparseShape(context->GetOptionalInputShape(1), {batch, hk, tokens, 128}) ||
                    !SparseShape(v, {batch, hv, tokens, 128}) ||
                    !SparseShape(context->GetOptionalInputShape(3), {batch, hv, tokens}) ||
                    !SparseShape(context->GetOptionalInputShape(5), {batch, hv, tokens}),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    OP_NAME, "k,v,beta,rawG", "storage/origin shape mismatch",
                    "Sparse key64 input storage must match the BNSD/BHT shapes."),
                return ge::GRAPH_FAILED);
    for (size_t index : {size_t(0), size_t(1), size_t(2)}) {
        const auto *desc = context->GetInputDesc(index);
        OP_CHECK_IF(desc == nullptr || desc->GetDataType() != ge::DT_BF16,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        OP_NAME, "q,k,v", "null or non-BF16 input descriptor",
                        "Sparse key64 requires BF16 q/k/v."),
                    return ge::GRAPH_FAILED);
    }
    for (size_t index : {size_t(3), size_t(5)}) {
        const auto *desc = context->GetOptionalInputDesc(index);
        OP_CHECK_IF((index < 6 && desc == nullptr) ||
                        (desc != nullptr && desc->GetDataType() != ge::DT_FLOAT),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        OP_NAME, "beta,rawG", "null or non-FP32 gate descriptor",
                        "Sparse key64 gate/beta must be FP32."),
                    return ge::GRAPH_FAILED);
    }
    const auto *qkvLayout = attrs->GetAttrPointer<int64_t>(5);
    const auto *oLayout = attrs->GetAttrPointer<int64_t>(6);
    OP_CHECK_IF((qkvLayout != nullptr && *qkvLayout != 0) ||
                    (oLayout != nullptr && *oLayout != 1),
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "qkvLayout,oLayout", "unsupported layout attribute",
                    "Sparse key64 requires BNSD input and BSND output."),
                return ge::GRAPH_FAILED);
    const auto *cu = context->GetOptionalInputShape(8);
    const auto *indices = context->GetOptionalInputShape(9);
    const bool varlen = cu != nullptr;
    int64_t sequenceCount = batch;
    uint64_t chunkCount = 0;
    if (varlen) {
        OP_CHECK_IF(batch != 1 || indices == nullptr || cu->GetStorageShape().GetDimNum() != 1 ||
                        cu->GetStorageShape().GetDim(0) < 2,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        OP_NAME, "cuSeqlens,chunkIndices", "invalid rank/count or physical B != 1",
                        "Varlen metadata requires B=1, present indices and rank-1 cuSeqlens with >=2 entries."),
                    return ge::GRAPH_FAILED);
        sequenceCount = cu->GetStorageShape().GetDim(0) - 1;
        const auto &is = indices->GetStorageShape();
        if (is.GetDimNum() == 1 && is.GetDim(0) > 0 && is.GetDim(0) % 2 == 0) {
            chunkCount = static_cast<uint64_t>(is.GetDim(0) / 2);
        } else if (is.GetDimNum() == 2 && is.GetDim(0) > 0 && is.GetDim(1) == 2) {
            chunkCount = static_cast<uint64_t>(is.GetDim(0));
        } else {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                OP_NAME, "chunkIndices", "unsupported storage shape",
                "chunk_indices must contain (seq,chunk) pairs.");
            return ge::GRAPH_FAILED;
        }
        for (size_t index : {size_t(8), size_t(9)}) {
            const auto *desc = context->GetOptionalInputDesc(index);
            OP_CHECK_IF(desc == nullptr || desc->GetDataType() != ge::DT_INT64,
                        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                            OP_NAME, "cuSeqlens,chunkIndices", "null or non-INT64 metadata descriptor",
                            "Varlen metadata must be INT64."),
                        return ge::GRAPH_FAILED);
        }
    } else {
        OP_CHECK_IF(indices != nullptr ||
                        !CheckedMulU64(static_cast<uint64_t>(batch),
                                       static_cast<uint64_t>((tokens + 63) / 64), &chunkCount),
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        OP_NAME, "chunkIndices,chunkCount", "unexpected indices or chunk-count overflow",
                        "Dense chunk metadata must be absent and chunkCount must fit uint64."),
                    return ge::GRAPH_FAILED);
    }
    const auto *initialShape = context->GetOptionalInputShape(7);
    OP_CHECK_IF(initialShape != nullptr &&
                    !SparseShapeTolerant(initialShape, {sequenceCount, hv, 128, 128}),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "initialState", "storage/origin shape mismatch",
                    "initial_state must have shape [sequenceCount,Hv,128,128]."),
                return ge::GRAPH_FAILED);

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t groups = platform.GetCoreNumAic();
    OP_CHECK_IF(groups == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "aicCoreNum", "0", "Sparse key64 requires AIC cores."),
                return ge::GRAPH_FAILED);

    // Match upstream/main's public switches without exporting anything in the
    // default o/final_state path. Sparse-only attributes follow the main prefix.
    const bool betaSigmoid = SparseBool(attrs, 15);
    const bool *useQkL2normAttr = attrs->GetAttrPointer<bool>(13);
    // Historical fused calls always normalized Q/K; only an explicit false
    // selects raw operands.
    const bool useQkL2norm = useQkL2normAttr == nullptr || *useQkL2normAttr;
    const bool writeQHat = SparseBool(attrs, 9);
    const bool writeH = SparseBool(attrs, 10);
    const bool writeBetaEff = SparseBool(attrs, 11);
    const bool writeGCumsum = SparseBool(attrs, 3);
    OP_CHECK_IF(writeQHat && !useQkL2norm,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "writeQHat,useQkL2norm", "writeQHat=true,useQkL2norm=false",
                    "L2 exports require use_qk_l2norm=true."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(writeBetaEff != betaSigmoid,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "writeBetaEff,betaSigmoid", std::to_string(writeBetaEff) + "," +
                        std::to_string(betaSigmoid), "output_beta_eff must match use_beta_sigmoid."),
                return ge::GRAPH_FAILED);
    for (size_t index : {size_t(8), size_t(9)}) {
        OP_CHECK_IF(context->GetOutputShape(index) == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        OP_NAME, "fusedOutputs", "missing output index=" + std::to_string(index)),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(writeQHat &&
                    (!SparseShapeTolerant(context->GetOutputShape(4), {batch, hk, tokens, 128}) ||
                     !SparseShapeTolerant(context->GetOutputShape(5), {batch, hk, tokens, 128}) ||
                     !SparseShapeTolerant(context->GetOutputShape(6), {batch, hk, tokens}) ||
                     !SparseShapeTolerant(context->GetOutputShape(7), {batch, hk, tokens})),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    OP_NAME, "qHat,kHat,qRstd,kRstd", "storage/origin shape mismatch",
                    "Fused Q/K L2Norm outputs must match the requested BNSD/BHT shapes."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(writeBetaEff && !SparseShapeTolerant(context->GetOutputShape(9), {batch, hv, tokens}),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "betaEff", "storage/origin shape mismatch",
                    "Fused beta_eff output must have shape [B,Hv,T]."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(writeGCumsum && !SparseShapeTolerant(context->GetOutputShape(2), {batch, hv, tokens}),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "gCumsum", "storage/origin shape mismatch",
                    "Fused g_cumsum output must have shape [B,Hv,T]."),
                return ge::GRAPH_FAILED);
    const int64_t hChunks = varlen ? static_cast<int64_t>(chunkCount)
                                   : static_cast<int64_t>(chunkCount) / batch;
    OP_CHECK_IF(writeH && !SparseShapeTolerant(context->GetOutputShape(8), {batch, hChunks, hv, 128, 128}),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    OP_NAME, "h", "storage/origin shape mismatch",
                    "Fused h output must have shape [B,NT,Hv,128,128]."),
                return ge::GRAPH_FAILED);

    ChunkGatedDeltaRuleFwdPipelinePlan plan{};
    const bool pipeline = BuildChunkGatedDeltaRuleFwdPipelinePlan(
        static_cast<uint64_t>(batch), static_cast<uint64_t>(hv),
        static_cast<uint64_t>(tokens), static_cast<uint64_t>(sequenceCount),
        chunkCount, varlen, static_cast<uint64_t>(groups), 512, &plan);
    OP_CHECK_IF(!pipeline,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "B,Hv,T,sequenceCount,chunkCount,aicCores", "invalid pipeline geometry",
                    "Sparse key64 requires one producer and one consumer group per chain."),
                return ge::GRAPH_FAILED);
    uint64_t totalChains = 0;
    OP_CHECK_IF(!CheckedMulU64(static_cast<uint64_t>(varlen ? sequenceCount : batch),
                               static_cast<uint64_t>(hv), &totalChains) ||
                    totalChains == 0 || totalChains > std::numeric_limits<uint32_t>::max(),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    OP_NAME, "chainCount", "zero or uint64 overflow",
                    "chainCount must be nonzero and fit uint32."),
                return ge::GRAPH_FAILED);

    GdnChunk64Sparse::FusedTilingData td{};
    td.batch = batch;
    td.sequenceCount = sequenceCount;
    td.keyHeads = hk;
    td.valueHeads = hv;
    td.tokens = tokens;
    td.totalChunks = static_cast<int64_t>(chunkCount);
    td.chunksPerBatch = varlen ? 0 : (tokens + 63) / 64;
    td.chainCount = plan.chainCount;
    td.maxChunks = plan.maxChunks;
    td.launchGroups = plan.launchGroups;
    td.gateSoftplus = 0;
    td.betaSigmoid = betaSigmoid;
    td.allowNegEigval = SparseBool(attrs, 8);
    td.useExp2 = SparseBool(attrs, 14);
    td.outputA = SparseBool(attrs, 16);
    td.writeH = writeH;
    td.useQkL2norm = useQkL2norm ? 1U : 0U;
    td.writeQHat = writeQHat ? 1U : 0U;
    td.writeGCumsum = writeGCumsum ? 1U : 0U;
    td.writeBetaEff = writeBetaEff ? 1U : 0U;
    td.storeFinalState = SparseBool(attrs, 0);
    td.stateVFirst = SparseBool(attrs, 7);
    td.varlen = varlen;
    td.hasALog = 0;
    td.hasDtBias = 0;
    td.reserved = 0;
    const double *scale = attrs->GetAttrPointer<double>(2);
    td.scale = scale == nullptr ? 1.0f : static_cast<float>(*scale);
    const auto *initialDesc = context->GetOptionalInputDesc(7);
    OP_CHECK_IF(initialDesc != nullptr && initialDesc->GetDataType() != ge::DT_FLOAT &&
                    initialDesc->GetDataType() != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    OP_NAME, "initialState", "non-FP32/BF16 dtype",
                    "initial_state must be FP32 or BF16."),
                return ge::GRAPH_FAILED);
    td.stateFp32 = initialDesc == nullptr || initialDesc->GetDataType() == ge::DT_FLOAT;

    if (varlen) {
        const auto *cuTensor = context->GetOptionalInputTensor(8);
        const int64_t *cuData = cuTensor == nullptr ? nullptr : cuTensor->GetData<int64_t>();
        if (cuData != nullptr) {
            uint32_t perChainMax = 0;
            for (int64_t seq = 0; seq < sequenceCount; ++seq) {
                const int64_t length = cuData[seq + 1] - cuData[seq];
                const uint32_t chunks = length <= 0 ? 0U : static_cast<uint32_t>((length + 63) / 64);
                perChainMax = chunks > perChainMax ? chunks : perChainMax;
            }
            if (perChainMax > 0 && perChainMax < td.maxChunks) {
                td.maxChunks = perChainMax;
            }
        }
    }

    // The owner AIV writes the complete inverse T. APrime is produced on the
    // Producer groups and consumed through a separate GM buffer.
    uint64_t cursor = 0;
    uint64_t aPrimeTiles = 0;
    uint64_t aPrimeBytes = 0;
    OP_CHECK_IF(!CheckedMulU64(chunkCount, static_cast<uint64_t>(hv), &aPrimeTiles) ||
                    !CheckedMulU64(aPrimeTiles, 64 * 64 * sizeof(uint16_t), &aPrimeBytes),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "workspace", "APrime workspace size overflow."),
                return ge::GRAPH_FAILED);
    td.workspaceOffset = cursor;
    OP_CHECK_IF(!CheckedAddU64(cursor, aPrimeBytes, &cursor),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "workspace", "APrime workspace allocation failed."),
                return ge::GRAPH_FAILED);

    // Full-chunk BF16 NZ QHat/KHat exchanged from Producer to Consumer. Each
    // tensor owns independent storage for every chunk, so Producer slot reuse
    // never depends on a Consumer consumption acknowledgement.
    uint64_t normalizedQKElements = 0;
    uint64_t normalizedQKBytes = 0;
    uint64_t normalizedQKTensorsBytes = 0;
    OP_CHECK_IF(!CheckedMulU64(chunkCount, static_cast<uint64_t>(hk), &normalizedQKElements) ||
                    !CheckedMulU64(normalizedQKElements, 64 * 128, &normalizedQKElements) ||
                    !CheckedMulU64(normalizedQKElements, sizeof(uint16_t), &normalizedQKBytes) ||
                    !CheckedMulU64(normalizedQKBytes, 2, &normalizedQKTensorsBytes),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "workspace", "Normalized Q/K workspace size overflow."),
                return ge::GRAPH_FAILED);
    td.normalizedQKOffset = cursor;
    OP_CHECK_IF(!CheckedAddU64(cursor, normalizedQKTensorsBytes, &cursor),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "workspace", "Normalized Q/K workspace allocation failed."),
                return ge::GRAPH_FAILED);
    td.workspaceBytes = cursor;

    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    uint64_t totalWorkspace = 0;
    OP_CHECK_IF(raw == nullptr || raw->GetCapacity() < sizeof(td) || workspace == nullptr ||
                    !CheckedAddU64(cursor, platform.GetLibApiWorkSpaceSize(), &totalWorkspace) ||
                    totalWorkspace > std::numeric_limits<size_t>::max(),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "tiling/workspace", "Sparse tiling/workspace allocation failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(memcpy_s(raw->GetData(), raw->GetCapacity(), &td, sizeof(td)) != EOK,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "tiling", "Sparse tiling serialization failed."),
                return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(td));
    workspace[0] = static_cast<size_t>(totalWorkspace);
    context->SetTilingKey(64);
    context->SetBlockDim(td.launchGroups);
    context->SetScheduleMode(1);
    OP_LOGD(OP_NAME,
            "Sparse key64: B=%ld Hk=%ld Hv=%ld T=%ld chains=%u maxChunks=%u groups=%u.",
            batch, hk, hv, tokens, td.chainCount, td.maxChunks, td.launchGroups);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
