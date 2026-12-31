// SPDX-License-Identifier: BSD-3-Clause
#include "vdn_forward_tiling.h"
#include "../arch22/vdn_forward_tiling_arch22.h"
#include "tiling/platform/platform_ascendc.h"
#include "err/ops_err.h"

namespace optiling {

ge::graphStatus Tiling4VdnForward(gert::TilingContext *context)
{
    using namespace vdn_forward_arch22;
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
    const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto cores = std::min(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2);
    OP_CHECK_IF(cores == 0,
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "No complete mixed AIC/AIV group available."),
                return ge::GRAPH_FAILED);
    VdnForwardTilingData data;
    int64_t frameTile = 0;
    if (!ValidateVideo(context, data)) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(!ValidateText(context, data),
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "Invalid projected text group or strides."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!ValidateGeometry(context, data, frameTile) || !PlanPanels(data, frameTile),
                OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                            "Invalid grid, short convolution, frame tile or 32-bit panel span."),
                return ge::GRAPH_FAILED);
    PlanNewton(data);
    auto *workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + PlanWorkspace(data, cores);
    context->SetBlockDim(cores);
    // 跨核同步点要求混合核组同时驻留。
    context->SetScheduleMode(1);
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(HEAD_DIM_128));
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

IMPL_OP_OPTILING(VdnForward).Tiling(Tiling4VdnForward);

} // namespace optiling
