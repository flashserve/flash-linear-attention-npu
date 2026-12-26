#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "../../op_kernel/kda_bwd_scan_tiling_key.h"
namespace optiling {
static ge::graphStatus TilingKdaBwdScan(gert::TilingContext *context)
{
    const auto *q = context->GetInputShape(0);
    const auto *dh = context->GetOutputShape(0);
    const auto *cu = context->GetOptionalInputShape(6);
    const auto *attrs = context->GetAttrs();
    auto *data = context->GetTilingData<KdaBwdScanTiling>();
    if (!data || !q || !dh || !attrs || !attrs->GetFloat(0) ||
        q->GetStorageShape().GetDimNum() != 4 || dh->GetStorageShape().GetDimNum() != 5) {
        return ge::GRAPH_FAILED;
    }
    data->batch = q->GetStorageShape().GetDim(0);
    data->heads = q->GetStorageShape().GetDim(1);
    data->tokens = q->GetStorageShape().GetDim(2);
    data->sequences = cu ? cu->GetStorageShape().GetDim(0) - 1 : data->batch;
    data->chunks = dh->GetStorageShape().GetDim(1);
    data->scale = *attrs->GetFloat(0);
    if (data->heads <= 0 || data->sequences <= 0 || data->tokens <= 0 || data->chunks <= 0 ||
        q->GetStorageShape().GetDim(3) != 128 || dh->GetStorageShape().GetDim(4) != 256) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    context->SetBlockDim(std::min<int64_t>(platform.GetCoreNumAiv(), data->sequences * data->heads * 2));
    context->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(cu != nullptr)));
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
struct ScanCompileInfo {};

static ge::graphStatus ParseKdaBwdScan(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(KdaBwdScan)
    .Tiling(TilingKdaBwdScan)
    .TilingParse<ScanCompileInfo>(ParseKdaBwdScan);
} // namespace optiling
