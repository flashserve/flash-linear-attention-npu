#include "kda_layer_tables.h"
#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>

#include "err/ops_err.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/kda_recoverssm_commit_compact_fused_tiling.h"
#include "../op_kernel/kda_recoverssm_commit_compact_fused_tiling_key.h"

namespace optiling {
namespace {
using namespace KdaRecoverssm;

ge::graphStatus Reject(gert::TilingContext *context, const char *parameter, const char *reason)
{
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), parameter, reason);
    return ge::GRAPH_FAILED;
}

bool IsVector(const gert::Shape &shape, int64_t length)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == length;
}

bool IsShape(const gert::Shape &shape, std::initializer_list<int64_t> expected)
{
    if (shape.GetDimNum() != expected.size()) return false;
    size_t axis = 0;
    for (int64_t dim : expected) if (shape.GetDim(axis++) != dim) return false;
    return true;
}

// GE omits strides for a contiguous view. Reconstruct only in that case.
bool ReadStrides(gert::TilingContext *context, size_t input, uint64_t *pitch)
{
    const auto &shape = context->GetInputShape(input)->GetOriginShape();
    const auto rank = shape.GetDimNum();
    const auto *strides = context->GetInputStride(input);
    const bool dense = strides == nullptr || strides->GetDimNum() == 0;
    if (!dense && strides->GetDimNum() != rank) return false;
    uint64_t next = 1;
    for (size_t n = rank; n > 0; --n) {
        const size_t i = n - 1;
        if (!dense && strides->GetStride(i) < 0) return false;
        pitch[i] = dense ? next : static_cast<uint64_t>(strides->GetStride(i));
        const uint64_t size = std::max<int64_t>(1, shape.GetDim(i));
        if (dense && next > std::numeric_limits<uint64_t>::max() / size) return false;
        if (dense) next *= size;
    }
    return true;
}

ge::graphStatus TileCommit(gert::TilingContext *context)
{
    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) return Reject(context, "attributes", "All dimensions and layout are required.");
    const auto *d = attrs->GetAttrPointer<int64_t>(0);
    const auto *p = attrs->GetAttrPointer<int64_t>(1);
    const auto *h = attrs->GetAttrPointer<int64_t>(2);
    const auto *c = attrs->GetAttrPointer<int64_t>(3);
    const auto *w = attrs->GetAttrPointer<int64_t>(4);
    const auto *s = attrs->GetAttrPointer<int64_t>(5);
    const auto *layout = attrs->GetAttrPointer<int64_t>(6);
    if (d == nullptr || p == nullptr || h == nullptr || c == nullptr || w == nullptr || s == nullptr ||
        layout == nullptr) return Reject(context, "attributes", "Missing required attribute.");
    if (*d <= 0 || *p <= 0 || *h <= 0 || *c <= 0 || *w <= 0 || *s < 0 || *s > *w ||
        *c > std::numeric_limits<int32_t>::max() || *w > std::numeric_limits<int32_t>::max() ||
        static_cast<uint64_t>(*h) > std::numeric_limits<uint64_t>::max() / (KeyDim * KeyDim)) {
        return Reject(context, "dimensions", "Invalid D/P/H/C/W/S.");
    }
    const bool pcw = *layout == 0;
    const bool pwc = *layout == 1;
    if (!pcw && !pwc) return Reject(context, "conv_state_layout", "Expected layout code 0 (PCW) or 1 (PWC).");

    for (size_t i = 0; i < 7; ++i) {
        const auto *shape = context->GetInputShape(i);
        const auto *desc = context->GetInputDesc(i);
        const auto &table = LayerTables[i];
        if (!shape || !desc || desc->GetDataType() != ge::DT_INT64 ||
            !MatchesLayerTable(shape->GetOriginShape(), *d, table)) {
            const std::string reason = "Expected INT64 " + LayerTableShape(*d, table) + ", got GE dtype " +
                (desc ? std::to_string(desc->GetDataType()) : "missing") + " and shape " +
                (shape ? ActualShape(shape->GetOriginShape()) : "missing");
            return Reject(context, table.name, reason.c_str());
        }
    }
    const auto *stateShape = context->GetInputShape(7);
    const auto *correctionShape = context->GetInputShape(8);
    const auto *convShape = context->GetInputShape(9);
    const auto *kShape = context->GetInputShape(10);
    const auto *gShape = context->GetInputShape(11);
    const auto *stateDesc = context->GetInputDesc(7);
    const auto *correctionDesc = context->GetInputDesc(8);
    const auto *convDesc = context->GetInputDesc(9);
    const auto *kDesc = context->GetInputDesc(10);
    const auto *gDesc = context->GetInputDesc(11);
    if (stateShape == nullptr || correctionShape == nullptr || convShape == nullptr || kShape == nullptr ||
        gShape == nullptr || stateDesc == nullptr || correctionDesc == nullptr || convDesc == nullptr ||
        kDesc == nullptr || gDesc == nullptr) return Reject(context, "tensor_descriptors", "Required tensor is missing.");
    if (!IsShape(stateShape->GetOriginShape(), {*p, *h, KeyDim, KeyDim}) ||
        !IsShape(correctionShape->GetOriginShape(), {*p, *h, *s, KeyDim})) {
        return Reject(context, "initial_state/correction", "Expected [P,H,128,128] and [P,H,S,128].");
    }
    if (pcw ? !IsShape(convShape->GetOriginShape(), {*p, *c, *w}) :
              !IsShape(convShape->GetOriginShape(), {*p, *w, *c})) {
        return Reject(context, "conv_state", "Shape does not match selected physical layout.");
    }
    const auto &keyShape = kShape->GetOriginShape();
    if (keyShape.GetDimNum() != 5) return Reject(context, "k", "Expected rank 5 [D,P,HK,S,128].");
    const int64_t keyHeads = keyShape.GetDim(2);
    if (keyHeads <= 0 || *h % keyHeads != 0) {
        const std::string reason = "Expected HV to be a positive multiple of HK with HK > 0, got HV=" +
            std::to_string(*h) + ", HK=" + std::to_string(keyHeads);
        return Reject(context, "k", reason.c_str());
    }
    if (!IsShape(kShape->GetOriginShape(), {*d, *p, keyHeads, *s, KeyDim}) ||
        !IsShape(gShape->GetOriginShape(), {*d, *p, keyHeads, *s, KeyDim}) ||
        kDesc->GetDataType() != gDesc->GetDataType()) {
        return Reject(context, "k/g", "k and g must have equal dtype and shape [D,P,HK,S,128].");
    }
    for (size_t input = 7; input <= 11; ++input) {
        const auto *desc = context->GetInputDesc(input);
        if (desc->GetDataType() != ge::DT_FLOAT && desc->GetDataType() != ge::DT_BF16)
            return Reject(context, "dtype", "Floating inputs must use FP32 or BF16.");
    }
    const char *requestNames[] = {"state_indices", "commit_lens", "final_state_indices",
        "boundary_state_indices", "boundary_recovery_lens"};
    const auto *firstRequest = context->GetInputShape(12);
    if (firstRequest == nullptr || firstRequest->GetOriginShape().GetDimNum() != 1 || firstRequest->GetOriginShape().GetDim(0) < 1)
        return Reject(context, requestNames[0], "Expected [B] with B>=1.");
    const int64_t requests = firstRequest->GetOriginShape().GetDim(0);
    for (size_t i = 0; i < 5; ++i) {
        const auto *shape = context->GetInputShape(12 + i);
        const auto *desc = context->GetInputDesc(12 + i);
        if (shape == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_INT32 ||
            !IsVector(shape->GetOriginShape(), requests)) {
            const auto reason = std::string("Expected INT32 [") + std::to_string(requests) +
                "], got GE dtype " + (desc ? std::to_string(desc->GetDataType()) : "missing") +
                ", rank " + (shape ? std::to_string(shape->GetOriginShape().GetDimNum()) : "missing") +
                ", length " + (shape && shape->GetOriginShape().GetDimNum() == 1 ?
                    std::to_string(shape->GetOriginShape().GetDim(0)) : "unavailable");
            return Reject(context, requestNames[i], reason.c_str());
        }
    }
    if (static_cast<uint64_t>(*d) > std::numeric_limits<uint64_t>::max() / requests)
        return Reject(context, "D/B", "D*B exceeds the work count range.");
    if (context->GetPlatformInfo() == nullptr) return Reject(context, "platform", "Platform information is required.");
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto arch = platform.GetCurNpuArch();
    if (arch != NpuArch::DAV_2201 && arch != NpuArch::DAV_3510) {
        return Reject(context, "platform", "RecoverSSM supports only DAV_2201 and DAV_3510.");
    }
    const bool a5 = arch == NpuArch::DAV_3510;
    const uint64_t workCount = static_cast<uint64_t>(*d) * requests;
    const uint64_t groups = std::min<uint64_t>(a5 ? platform.GetCoreNumAiv() : platform.GetCoreNumAiv() / 2, workCount);
    if (workCount != 0 && groups == 0) return Reject(context, "platform", "A2/A3 requires two available AIVs.");
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (!HasCommitUb(ubBytes, a5))
        return Reject(context, "platform", "AIV UB is below the Stage 0 budget.");
    const uint32_t mode = (stateDesc->GetDataType() == ge::DT_BF16 ? 1U : 0U) |
        (correctionDesc->GetDataType() == ge::DT_BF16 ? 2U : 0U) |
        (kDesc->GetDataType() == ge::DT_BF16 ? 4U : 0U) |
        (convDesc->GetDataType() == ge::DT_BF16 ? 8U : 0U);
    CommitTiling tiling{static_cast<uint64_t>(*d), static_cast<uint64_t>(*p), static_cast<uint64_t>(*h),
        static_cast<uint64_t>(requests), workCount, static_cast<uint64_t>(groups), 0,
        KeyDim * KeyDim, KeyDim, 1,
        static_cast<uint64_t>(*h) * KeyDim * KeyDim,
        static_cast<uint64_t>(*s) * KeyDim, static_cast<uint64_t>(KeyDim), 1,
        static_cast<uint64_t>(*s) * 2 * KeyDim, static_cast<uint64_t>(2 * KeyDim),
        static_cast<uint32_t>(*c), static_cast<uint32_t>(*w),
        static_cast<uint32_t>(*s), a5 ? A5Rows : A2A3Rows, a5 ? A5TokenTile : A2A3TokenTile,
        pcw ? 0U : 1U, stateDesc->GetDataType() == ge::DT_BF16,
        correctionDesc->GetDataType() == ge::DT_BF16, kDesc->GetDataType() == ge::DT_BF16,
        convDesc->GetDataType() == ge::DT_BF16};
    tiling.valueHeadsPerKeyHead = static_cast<uint64_t>(*h / keyHeads);
    tiling.stateFields = context->GetInputShape(0)->GetOriginShape().GetDimNum() == 2 ? 5 : 1;
    tiling.correctionFields = context->GetInputShape(2)->GetOriginShape().GetDimNum() == 2 ? 4 : 1;
    for (size_t i = 0; i < 7; ++i) {
        uint64_t pitch[2]{};
        if (!ReadStrides(context, i, pitch)) {
            const auto *strides = context->GetInputStride(i);
            std::string actual = "[";
            if (strides) for (size_t axis = 0; axis < strides->GetDimNum(); ++axis) {
                if (axis) actual += ",";
                actual += std::to_string(strides->GetStride(axis));
            }
            const auto reason = "Expected representable non-negative strides for shape " +
                ActualShape(context->GetInputShape(i)->GetOriginShape()) + ", got " + actual + "]";
            return Reject(context, LayerTables[i].name, reason.c_str());
        }
        tiling.tablePitch[i] = pitch[0];
        if (i == 0) tiling.stateFieldPitch = pitch[1];
        if (i == 2) tiling.correctionFieldPitch = pitch[1];
    }
    for (size_t i = 0; i < 5; ++i) {
        if (!ReadStrides(context, 12 + i, &tiling.requestPitch[i]))
            return Reject(context, requestNames[i], "Invalid request stride.");
    }
    if (!ReadStrides(context, 10, tiling.keyPitch) || !ReadStrides(context, 11, tiling.gatePitch))
        return Reject(context, "k/g", "Invalid cache strides.");
    uint64_t statePitch[4], correctionPitch[4];
    if (!ReadStrides(context, 7, statePitch) || !ReadStrides(context, 8, correctionPitch))
        return Reject(context, "initial_state/correction", "Invalid reference strides.");
    tiling.stateBlockStride = statePitch[0];
    tiling.stateHeadStride = statePitch[1];
    tiling.stateVStride = statePitch[2];
    tiling.stateKStride = statePitch[3];
    tiling.correctionHeadStride = correctionPitch[1];
    tiling.correctionTokenStride = correctionPitch[2];
    tiling.correctionVStride = correctionPitch[3];
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(tiling) || workspace == nullptr)
        return Reject(context, "tiling", "Tiling output storage is unavailable.");
    std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
    raw->SetDataSize(sizeof(tiling));
    workspace[0] = 0;
    context->SetBlockDim(groups == 0 ? 1 : static_cast<uint32_t>(a5 ? groups : groups * 2));
    context->SetTilingKey(GET_TPL_TILING_KEY(mode));
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus ParseCommit(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(KdaRecoverssmCommitCompactFused)
    .Tiling(TileCommit)
    .TilingParse<KdaRecoverssm::CommitCompileInfo>(ParseCommit);
} // namespace optiling
