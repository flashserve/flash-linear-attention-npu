/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#include "op_common/log/log.h"
#include "chunk_gated_delta_rule_fwd_chunk_64_tiling.h"
#include "../../../op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_arch35_struct.h"
#include "../../../op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_arch35_tiling_key.h"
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

ge::graphStatus TilingForChunkGatedDeltaRuleFwdChunk64(gert::TilingContext *context)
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
    const auto *gateLayout = attrs->GetAttrPointer<int64_t>(4);
    const auto *qkvLayout = attrs->GetAttrPointer<int64_t>(5);
    const bool bsnd = qkvLayout != nullptr && *qkvLayout == 1;
    const int64_t hk = qs.GetDim(bsnd ? 2 : 1);
    const int64_t tokens = qs.GetDim(bsnd ? 1 : 2);
    const int64_t hv = v->GetStorageShape().GetDim(bsnd ? 2 : 1);
    const int64_t *chunkSize = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_IF(batch <= 0 || hk <= 0 || hv <= 0 || tokens <= 0 || hk > hv || hv % hk != 0 ||
                    qs.GetDim(3) != 128 || chunkSize == nullptr || *chunkSize != 64,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "B,Hk,Hv,T,K,chunkSize", "invalid dimension/head-ratio/chunk combination",
                    "Sparse key64 requires B/Hk/Hv/T>0, Hk<=Hv, Hv%Hk==0, K=V=128, chunk=64."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SparseShape(context->GetOptionalInputShape(1), {batch, bsnd ? tokens : hk, bsnd ? hk : tokens, 128}) ||
                    !SparseShape(v, {batch, bsnd ? tokens : hv, bsnd ? hv : tokens, 128}) ||
                    !SparseShape(context->GetOptionalInputShape(3), {batch, hv, tokens}) ||
                    !SparseShape(context->GetOptionalInputShape(5), {batch, hv, tokens}),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    OP_NAME, "k,v,beta,rawG", "storage/origin shape mismatch",
                    "Sparse key64 input storage must match the selected QKV and gate layouts."),
                return ge::GRAPH_FAILED);
    for (size_t index : {size_t(0), size_t(1), size_t(2)}) {
        const auto *desc = context->GetInputDesc(index);
        OP_CHECK_IF(desc == nullptr || desc->GetDataType() != ge::DT_BF16,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        OP_NAME, "q,k,v", "null or non-BF16 input descriptor",
                        "Sparse key64 requires BF16 q/k/v."),
                    return ge::GRAPH_FAILED);
    }
    const auto *beta = context->GetOptionalInputDesc(3);
    const auto *rawG = context->GetOptionalInputDesc(5);
    OP_CHECK_IF(beta == nullptr || rawG == nullptr || beta->GetDataType() != rawG->GetDataType() ||
                    (beta->GetDataType() != ge::DT_FLOAT && beta->GetDataType() != ge::DT_BF16),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    OP_NAME, "beta,rawG", "invalid gate descriptor",
                    "BHT gates must have matching FP32 or BF16 dtypes."),
                return ge::GRAPH_FAILED);
    const auto *oLayout = attrs->GetAttrPointer<int64_t>(6);
    OP_CHECK_IF((gateLayout != nullptr && *gateLayout != 0) ||
                    (qkvLayout != nullptr && *qkvLayout != 0 && !bsnd) ||
                    (oLayout != nullptr && *oLayout != 1),
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    OP_NAME, "rawGLayout,qkvLayout,oLayout", "unsupported layout attribute",
                    "Expected BNSD/BHT or BSND/BHT inputs and BSND output."),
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

    const bool *normAttr = attrs->GetAttrPointer<bool>(14);
    const bool useQkL2norm = normAttr == nullptr || *normAttr;
    const bool writeQHat = SparseBool(attrs, 9);
    const bool writeH = SparseBool(attrs, 10);
    const bool writeBetaEff = SparseBool(attrs, 11);
    const bool writeGCumsum = SparseBool(attrs, 3);
    OP_CHECK_IF(writeQHat && !useQkL2norm,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    OP_NAME, "is_out_l2norm", "Q/K normalization outputs require use_qk_l2norm"),
                return ge::GRAPH_FAILED);
    for (size_t index : {size_t(8), size_t(9)}) {
        OP_CHECK_IF(context->GetOutputShape(index) == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        OP_NAME, "fusedOutputs", "missing output index=" + std::to_string(index)),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(writeQHat &&
                    (!SparseShapeTolerant(context->GetOutputShape(4), {batch, bsnd ? tokens : hk, bsnd ? hk : tokens, 128}) ||
                     !SparseShapeTolerant(context->GetOutputShape(5), {batch, bsnd ? tokens : hk, bsnd ? hk : tokens, 128}) ||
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

    ChunkGatedDeltaRuleFwdChunk64::FusedTilingData td{};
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
    td.allowNegEigval = SparseBool(attrs, 8);
    td.outputA = SparseBool(attrs, 13);
    td.writeH = writeH;
    td.useQkL2norm = useQkL2norm;
    td.writeQHat = writeQHat ? 1U : 0U;
    td.writeGCumsum = writeGCumsum ? 1U : 0U;
    td.writeBetaEff = writeBetaEff ? 1U : 0U;
    td.storeFinalState = SparseBool(attrs, 0);
    td.stateVFirst = SparseBool(attrs, 7);
    td.varlen = varlen;
    td.hasALog = 0;
    td.hasDtBias = 0;
    td.sequenceMajor = bsnd;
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

    // On Ascend960DT (DAV_9201, MIX_AIC_1_1), each group has 1 AIC + 1 AIV:
    // - When 4 * chainCount <= aicCoreNum and maxChunks >= 2, instantiate the
    //   kernel template branch DUAL_CONSUMER=1 (2P+2C: 2 even/odd Producers +
    //   2 half-state Consumers per chain) to halve the Consumer critical path.
    // - When 3 * chainCount <= aicCoreNum < 4 * chainCount and maxChunks >= 2,
    //   use 2P+1C on DUAL_CONSUMER=0.
    // - Otherwise use 1P+1C on DUAL_CONSUMER=0.
    const bool isArch92 = platform.GetCurNpuArch() == NpuArch::DAV_9201;
    const bool useArch92DualConsumer =
        isArch92 && td.maxChunks >= 2U &&
        static_cast<uint64_t>(td.chainCount) * 4ULL <= static_cast<uint64_t>(groups);
    const bool useArch92TwoProducers =
        !useArch92DualConsumer && isArch92 && td.maxChunks >= 2U &&
        static_cast<uint64_t>(td.chainCount) * 3ULL <= static_cast<uint64_t>(groups);
    if (useArch92DualConsumer) {
        td.launchGroups = 4U * td.chainCount;
    } else if (useArch92TwoProducers) {
        td.launchGroups = 3U * td.chainCount;
    }

    // Each active producer/consumer slot owns a fixed row of the ring.
    constexpr uint64_t ring = ChunkGatedDeltaRuleFwdChunk64::kRingChunks;
    const uint64_t activeSlots = (useArch92DualConsumer || useArch92TwoProducers)
                                     ? static_cast<uint64_t>(td.chainCount)
                                     : static_cast<uint64_t>(td.launchGroups / 2U);
    const uint64_t tiles = activeSlots * ring;
    const uint64_t matrixBytes = tiles * 64U * 64U * sizeof(uint16_t);
    const uint64_t normBytes = tiles * 64U * 128U * sizeof(uint16_t);
    td.workspaceOffset = 0;
    td.normalizedQKOffset = 2 * matrixBytes;
    const uint64_t cursor = td.normalizedQKOffset + 2 * normBytes;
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
    context->SetTilingKey(GET_TPL_TILING_KEY(GDN_TPL_BF16, static_cast<uint64_t>(64),
                                             static_cast<uint64_t>(useArch92DualConsumer ? 1 : 0)));
    context->SetBlockDim(td.launchGroups);
    context->SetScheduleMode(1);
    OP_LOGD(OP_NAME,
            "Sparse key64 (dualConsumer=%d): B=%ld Hk=%ld Hv=%ld T=%ld chains=%u maxChunks=%u groups=%u.",
            useArch92DualConsumer ? 1 : 0, batch, hk, hv, tokens, td.chainCount, td.maxChunks, td.launchGroups);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
