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

namespace optiling
{
namespace
{
using namespace KdaRecoverssm;

// Attribute order in the GE operator definition.
enum AttributeIndex : size_t {
    LayersAttr,
    BlocksAttr,
    HeadsAttr,
    ChannelsAttr,
    HistoryAttr,
    CacheTokensAttr,
    ConvLayoutAttr
};

ge::graphStatus Reject(gert::TilingContext *context, const char *parameter, const std::string &reason)
{
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), parameter, reason.c_str());
    return ge::GRAPH_FAILED;
}

constexpr const char *FloatingNames[] = {"initial_state", "correction", "conv_state", "k", "g"};
constexpr const char *RequestNames[] = {"state_indices", "commit_lens", "final_state_indices", "boundary_state_indices",
                                        "boundary_recovery_lens"};

const char *InputName(size_t input)
{
    if (input < StateRefInput) {
        return LayerTables[input].name;
    }
    return input < StateIndicesInput ? FloatingNames[input - StateRefInput] : RequestNames[input - StateIndicesInput];
}

bool IsVector(const gert::Shape &shape, int64_t length)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == length;
}

bool CheckShape(gert::TilingContext *context, size_t input, std::initializer_list<int64_t> expected)
{
    const auto &shape = context->GetInputShape(input)->GetOriginShape();
    size_t axis = 0;
    bool matches = shape.GetDimNum() == expected.size();
    for (int64_t dim : expected) {
        matches = matches && shape.GetDim(axis++) == dim;
    }
    if (!matches) {
        std::string dims = "[";
        for (int64_t dim : expected) {
            if (dims.size() > 1) {
                dims += ",";
            }
            dims += std::to_string(dim);
        }
        Reject(context, InputName(input), "Expected " + dims + "], got " + ActualShape(shape));
    }
    return matches;
}

// GE omits strides for a contiguous view. Reconstruct only in that case.
bool ReadStrides(gert::TilingContext *context, size_t input, uint64_t *pitch)
{
    const auto &shape = context->GetInputShape(input)->GetOriginShape();
    const auto rank = shape.GetDimNum();
    const auto *strides = context->GetInputStride(input);
    const bool dense = strides == nullptr || strides->GetDimNum() == 0;
    const auto reject = [&](const std::string &why) {
        Reject(context, InputName(input),
               "Expected representable non-negative element strides for " + ActualShape(shape) + ", " + why);
        return false;
    };
    if (!dense && strides->GetDimNum() != rank) {
        return reject("got stride rank " + std::to_string(strides->GetDimNum()));
    }
    uint64_t next = 1;
    for (size_t n = rank; n > 0; --n) {
        const size_t i = n - 1;
        if (!dense && strides->GetStride(i) < 0) {
            return reject("got " + std::to_string(strides->GetStride(i)) + " on axis " + std::to_string(i));
        }
        pitch[i] = dense ? next : static_cast<uint64_t>(strides->GetStride(i));
        const uint64_t size = std::max<int64_t>(1, shape.GetDim(i));
        if (dense && next > std::numeric_limits<uint64_t>::max() / size) {
            return reject("dense stride overflows on axis " + std::to_string(i));
        }
        if (dense) {
            next *= size;
        }
    }
    return true;
}

ge::graphStatus TileCommit(gert::TilingContext *context)
{
    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return Reject(context, "attributes", "All dimensions and layout are required.");
    }
    const auto *d = attrs->GetAttrPointer<int64_t>(LayersAttr);
    const auto *p = attrs->GetAttrPointer<int64_t>(BlocksAttr);
    const auto *h = attrs->GetAttrPointer<int64_t>(HeadsAttr);
    const auto *c = attrs->GetAttrPointer<int64_t>(ChannelsAttr);
    const auto *w = attrs->GetAttrPointer<int64_t>(HistoryAttr);
    const auto *s = attrs->GetAttrPointer<int64_t>(CacheTokensAttr);
    const auto *layout = attrs->GetAttrPointer<int64_t>(ConvLayoutAttr);
    if (d == nullptr || p == nullptr || h == nullptr || c == nullptr || w == nullptr || s == nullptr ||
        layout == nullptr) {
        return Reject(context, "attributes", "Missing required attribute.");
    }
    if (!ValidConvExtent(*c)) {
        return Reject(context, "channels", ConvExtentError(*c).c_str());
    }
    if (!ValidConvExtent(*w)) {
        return Reject(context, "history", ConvExtentError(*w).c_str());
    }
    if (*d <= 0 || *p <= 0 || *h <= 0 || *s < 0 || *s > *w ||
        static_cast<uint64_t>(*h) > std::numeric_limits<uint64_t>::max() / (KeyDim * KeyDim)) {
        return Reject(
            context, "dimensions",
            "Expected D,P,H > 0, H*128*128 representable and 0 <= S <= W, got D/P/H/S/W=" + std::to_string(*d) + "/" +
                std::to_string(*p) + "/" + std::to_string(*h) + "/" + std::to_string(*s) + "/" + std::to_string(*w));
    }
    const bool pcw = *layout == 0;
    const bool pwc = *layout == 1;
    if (!pcw && !pwc) {
        return Reject(context, "conv_state_layout", "Expected 0 (PCW) or 1 (PWC), got " + std::to_string(*layout));
    }

    for (size_t i = 0; i < StateRefInput; ++i) {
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
    for (size_t input = StateRefInput; input <= GateInput; ++input) {
        const auto *desc = context->GetInputDesc(input);
        if (!desc || !context->GetInputShape(input)) {
            return Reject(context, InputName(input), "Expected a tensor descriptor and shape, got null.");
        }
        if (desc->GetDataType() != ge::DT_FLOAT && desc->GetDataType() != ge::DT_BF16) {
            return Reject(context, InputName(input),
                          "Expected FP32 or BF16, got GE dtype " + std::to_string(desc->GetDataType()));
        }
    }
    const auto *stateDesc = context->GetInputDesc(StateRefInput);
    const auto *correctionDesc = context->GetInputDesc(CorrectionRefInput);
    const auto *convDesc = context->GetInputDesc(ConvRefInput);
    const auto *kDesc = context->GetInputDesc(KeyInput);
    const auto *gDesc = context->GetInputDesc(GateInput);
    if (!CheckShape(context, StateRefInput, {*p, *h, KeyDim, KeyDim}) || !CheckShape(context, CorrectionRefInput, {*p, *h, *s, KeyDim}) ||
        !CheckShape(context, ConvRefInput, {*p, pcw ? *c : *w, pcw ? *w : *c})) {
        return ge::GRAPH_FAILED;
    }
    const auto &keyShape = context->GetInputShape(KeyInput)->GetOriginShape();
    if (keyShape.GetDimNum() != 5) {
        return Reject(context, "k", "Expected [D,P,HK,S,128], got " + ActualShape(keyShape));
    }
    const int64_t keyHeads = keyShape.GetDim(2);
    if (keyHeads <= 0 || *h % keyHeads != 0) {
        const std::string reason =
            "Expected HV to be a positive multiple of HK with HK > 0, got HV=" + std::to_string(*h) +
            ", HK=" + std::to_string(keyHeads);
        return Reject(context, "k", reason.c_str());
    }
    if (!CheckShape(context, KeyInput, {*d, *p, keyHeads, *s, KeyDim}) ||
        !CheckShape(context, GateInput, {*d, *p, keyHeads, *s, KeyDim})) {
        return ge::GRAPH_FAILED;
    }
    if (kDesc->GetDataType() != gDesc->GetDataType()) {
        return Reject(context, "g",
                      "Expected k GE dtype " + std::to_string(kDesc->GetDataType()) + ", got " +
                          std::to_string(gDesc->GetDataType()));
    }
    const auto *firstRequest = context->GetInputShape(StateIndicesInput);
    if (!firstRequest || firstRequest->GetOriginShape().GetDimNum() != 1 ||
        firstRequest->GetOriginShape().GetDim(0) < 1) {
        return Reject(context, RequestNames[0],
                      "Expected [B] with B>=1, got " +
                          (firstRequest ? ActualShape(firstRequest->GetOriginShape()) : "null"));
    }
    const int64_t requests = firstRequest->GetOriginShape().GetDim(0);
    for (size_t i = 0; i < 5; ++i) {
        const auto *shape = context->GetInputShape(StateIndicesInput + i);
        const auto *desc = context->GetInputDesc(StateIndicesInput + i);
        if (shape == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_INT32 ||
            !IsVector(shape->GetOriginShape(), requests)) {
            const auto reason =
                std::string("Expected INT32 [") + std::to_string(requests) + "], got GE dtype " +
                (desc ? std::to_string(desc->GetDataType()) : "missing") + ", rank " +
                (shape ? std::to_string(shape->GetOriginShape().GetDimNum()) : "missing") + ", length " +
                (shape && shape->GetOriginShape().GetDimNum() == 1 ? std::to_string(shape->GetOriginShape().GetDim(0))
                                                                   : "unavailable");
            return Reject(context, RequestNames[i], reason.c_str());
        }
    }
    if (static_cast<uint64_t>(*d) > std::numeric_limits<uint64_t>::max() / requests) {
        return Reject(context, "D/B", "D*B exceeds the work count range.");
    }
    if (context->GetPlatformInfo() == nullptr) {
        return Reject(context, "platform", "Platform information is required.");
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto arch = platform.GetCurNpuArch();
    if (arch != NpuArch::DAV_2201 && arch != NpuArch::DAV_3510) {
        return Reject(context, "platform", "RecoverSSM supports only DAV_2201 and DAV_3510.");
    }
    const bool a5 = arch == NpuArch::DAV_3510;
    const uint64_t workCount = static_cast<uint64_t>(*d) * requests;
    const uint64_t groups = std::min<uint64_t>(a5 ? platform.GetCoreNumAiv() : platform.GetCoreNumAiv() / 2, workCount);
    if (groups == 0) {
        return Reject(context, "platform",
                      "Expected at least " + std::to_string(a5 ? 1 : 2) + " AIVs, got " +
                          std::to_string(platform.GetCoreNumAiv()));
    }
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (!HasCommitUb(ubBytes, a5)) {
        return Reject(
            context, "platform",
            "Expected at least " +
                std::to_string((a5 ? CommitUbBytes(A5Rows, A5TokenTile) : CommitUbBytes(A2A3Rows, A2A3TokenTile)) +
                               UbGuard) +
                " UB bytes, got " + std::to_string(ubBytes));
    }
    const uint32_t mode =
        (stateDesc->GetDataType() == ge::DT_BF16 ? StateBf16Mask : 0U) | (correctionDesc->GetDataType() == ge::DT_BF16 ? CorrectionBf16Mask : 0U) |
        (kDesc->GetDataType() == ge::DT_BF16 ? KgBf16Mask : 0U) | (convDesc->GetDataType() == ge::DT_BF16 ? ConvBf16Mask : 0U);
    CommitTiling tiling{static_cast<uint64_t>(*d),
                        static_cast<uint64_t>(*p),
                        static_cast<uint64_t>(*h),
                        static_cast<uint64_t>(requests),
                        workCount,
                        static_cast<uint64_t>(groups),
                        0,
                        KeyDim * KeyDim,
                        KeyDim,
                        1,
                        static_cast<uint64_t>(*h) * KeyDim * KeyDim,
                        static_cast<uint64_t>(*s) * KeyDim,
                        static_cast<uint64_t>(KeyDim),
                        1,
                        static_cast<uint64_t>(*s) * 2 * KeyDim,
                        static_cast<uint64_t>(2 * KeyDim),
                        static_cast<uint32_t>(*c),
                        static_cast<uint32_t>(*w),
                        static_cast<uint32_t>(*s),
                        a5 ? A5Rows : A2A3Rows,
                        a5 ? A5TokenTile : A2A3TokenTile,
                        pcw ? 0U : 1U,
                        stateDesc->GetDataType() == ge::DT_BF16,
                        correctionDesc->GetDataType() == ge::DT_BF16,
                        kDesc->GetDataType() == ge::DT_BF16,
                        convDesc->GetDataType() == ge::DT_BF16};
    tiling.valueHeadsPerKeyHead = static_cast<uint64_t>(*h / keyHeads);
    tiling.stateFields = context->GetInputShape(0)->GetOriginShape().GetDimNum() == 2 ? 5 : 1;
    tiling.correctionFields = context->GetInputShape(2)->GetOriginShape().GetDimNum() == 2 ? 4 : 1;
    for (size_t i = 0; i < StateRefInput; ++i) {
        uint64_t pitch[2]{};
        if (!ReadStrides(context, i, pitch)) {
            return ge::GRAPH_FAILED;
        }
        tiling.tablePitch[i] = pitch[0];
        if (i == 0) {
            tiling.stateFieldPitch = pitch[1];
        }
        if (i == 2) {
            tiling.correctionFieldPitch = pitch[1];
        }
    }
    for (size_t i = 0; i < 5; ++i) {
        if (!ReadStrides(context, StateIndicesInput + i, &tiling.requestPitch[i])) {
            return ge::GRAPH_FAILED;
        }
    }
    if (!ReadStrides(context, KeyInput, tiling.keyPitch) || !ReadStrides(context, GateInput, tiling.gatePitch)) {
        return ge::GRAPH_FAILED;
    }
    uint64_t statePitch[4], correctionPitch[4];
    if (!ReadStrides(context, StateRefInput, statePitch) || !ReadStrides(context, CorrectionRefInput, correctionPitch)) {
        return ge::GRAPH_FAILED;
    }
    tiling.stateBlockStride = statePitch[0];
    tiling.stateHeadStride = statePitch[1];
    tiling.stateVStride = statePitch[2];
    tiling.stateKStride = statePitch[3];
    tiling.correctionHeadStride = correctionPitch[1];
    tiling.correctionTokenStride = correctionPitch[2];
    tiling.correctionVStride = correctionPitch[3];
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(tiling) || workspace == nullptr) {
        return Reject(context, "tiling", "Tiling output storage is unavailable.");
    }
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
