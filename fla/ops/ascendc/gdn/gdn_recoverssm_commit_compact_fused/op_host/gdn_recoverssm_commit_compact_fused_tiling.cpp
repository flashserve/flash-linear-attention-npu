// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstring>
#include <string>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "gdn_commit_check.h"

namespace optiling {
namespace {
void Invalid(const char *name, const std::string &actual, const std::string &expected)
{
    constexpr const char *op = "GdnRecoverssmCommitCompactFused";
#ifdef OP_LOGE_FOR_INVALID_VALUE
    OP_LOGE_FOR_INVALID_VALUE(op, name, actual, expected);
#else
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(op, name, actual.c_str(), expected.c_str());
#endif
}

struct TilingInputs {
    gert::TilingContext *ctx;
    int64_t nullId;
    bool align;

    size_t Count(size_t group) const
    {
        auto info = ctx->GetIrInputInstanceInfo(group);
        return info ? info->GetInstanceNum() : 0;
    }

    bool Get(size_t group, size_t layer, gdn::Tensor &t) const
    {
        auto shape = ctx->GetDynamicInputShape(group, layer);
        auto desc = ctx->GetDynamicInputDesc(group, layer);
        if (!shape || !desc) return false;
        t.originFormat = desc->GetOriginFormat();
        t.storageFormat = desc->GetStorageFormat();
        const auto &s = shape->GetOriginShape();
        t.dtype = desc->GetDataType();
        t.dims.resize(s.GetDimNum());
        for (size_t i = 0; i < t.dims.size(); ++i) t.dims[i] = s.GetDim(i);
        return true;
    }

    int64_t NullId() const { return nullId; }
    bool Align() const { return align; }
};

ge::graphStatus TileGdnCommit(gert::TilingContext *ctx)
{
    if (!ctx) return ge::GRAPH_FAILED;
    auto attrs = ctx->GetAttrs();
    if (!attrs || !attrs->GetInt(0) || !attrs->GetBool(1)) {
        Invalid("attributes", "missing", "null_block_id and align_mode");
        return ge::GRAPH_FAILED;
    }
    GdnCommitTiling p{};
    gdn::Error error;
    const TilingInputs inputs{ctx, *attrs->GetInt(0), *attrs->GetBool(1)};
    if (!gdn::Validate(inputs, p, error)) {
        Invalid(error.name.c_str(), error.actual, error.expected);
        return ge::GRAPH_FAILED;
    }
    if (!ctx->GetPlatformInfo()) {
        Invalid("platform", "absent", "platform information");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    // Two independent 64-row tiles per (layer, request, head).
    p.tasks = 2 * p.layers * p.batch * p.heads;
    // A valid empty plan launches one idle block. No task reads or writes any tensor.
    uint32_t cores = std::min<uint32_t>(platform.GetCoreNumAiv(), std::max<uint32_t>(1, p.tasks));
    auto buf = ctx->GetRawTilingData();
    auto workspace = ctx->GetWorkspaceSizes(1);
    // Platform UB excludes reserved bytes. Match the VECCALC allocation in GdnCommit::Process.
    if (!cores) {
        Invalid("AIV cores", "0", "at least 1");
        return ge::GRAPH_FAILED;
    }
    constexpr uint64_t requiredUb = 160 * 1024;
    if (ub < requiredUb) {
        Invalid("UB", std::to_string(ub) + " bytes", "at least " + std::to_string(requiredUb) + " bytes");
        return ge::GRAPH_FAILED;
    }
    if (!buf || buf->GetCapacity() < sizeof(p) || !buf->GetData()) {
        const auto actual = buf && buf->GetData() ? std::to_string(buf->GetCapacity()) + " bytes" : "absent";
        Invalid("tiling buffer", actual, "at least " + std::to_string(sizeof(p)) + " bytes");
        return ge::GRAPH_FAILED;
    }
    if (!workspace) {
        Invalid("workspace", "absent", "at least one workspace slot");
        return ge::GRAPH_FAILED;
    }
    // All operator scratch is in UB. Reserve only the platform's library workspace.
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    ctx->SetBlockDim(cores);
    ctx->SetTilingKey(0);
    std::memcpy(buf->GetData(), &p, sizeof(p));
    buf->SetDataSize(sizeof(p));
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(GdnRecoverssmCommitCompactFused).Tiling(TileGdnCommit);
} // namespace optiling
