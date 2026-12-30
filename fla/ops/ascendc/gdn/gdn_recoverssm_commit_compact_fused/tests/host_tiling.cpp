// SPDX-License-Identifier: BSD-3-Clause
#include <acl/acl.h>
#include <base/context_builder/op_tiling_context_builder.h>
#include <exe_graph/runtime/runtime_tensor.h>
#include <platform/platform_info.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include "../op_host/gdn_recoverssm_commit_compact_fused_tiling.cpp"

namespace {
static_assert(sizeof(GdnCommitTiling) == 56);

struct Case {
    const char *name;
    bool valid;
    size_t group = 1, layer = 0;
    ge::Format origin = ge::FORMAT_ND, storage = ge::FORMAT_ND;
    size_t capacity = 56;
    int64_t channels = 1, width = 1;
};

bool Run(fe::PlatFormInfos &platform, const Case &test)
{
    // Only descriptors are needed, including for the element-count boundary.
    std::vector<uint32_t> groups = {2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1};
    const std::vector<int64_t> dims[] = {{1, test.channels, test.width}, {1, 2, 128, 128},
        {1, 2, 1, 128}, {1, 1, 1, 128}, {1, 2, 1}, {1}};
    const ge::DataType types[] = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16};
    std::array<gert::Tensor, 16> tensors{};
    std::vector<gert::Tensor *> inputs, outputs;
    for (size_t g = 0; g < groups.size(); ++g) {
        const auto &shape = dims[g < 5 ? g : 5];
        for (size_t l = 0; l < groups[g]; ++l) {
            auto &t = tensors[inputs.size()];
            bool selected = g == test.group && l == test.layer;
            t.SetDataType(g < 5 ? types[g] : ge::DT_INT32);
            t.SetOriginFormat(selected ? test.origin : ge::FORMAT_ND);
            t.SetStorageFormat(selected ? test.storage : ge::FORMAT_ND);
            t.MutableOriginShape().SetDimNum(shape.size());
            for (size_t i = 0; i < shape.size(); ++i) t.MutableOriginShape().SetDim(i, shape[i]);
            t.MutableStorageShape() = t.GetOriginShape();
            inputs.push_back(&t);
            if (g < 2) outputs.push_back(&t);
        }
    }
    auto memory = gert::ContinuousVector::Create<size_t>(1);
    auto *workspace = reinterpret_cast<gert::ContinuousVector *>(memory.get());
    uint64_t info = 0;
    int64_t nullId = 0;
    bool align = true;
    constexpr auto name = "GdnRecoverssmCommitCompactFused";
    gert::OpTilingContextBuilder builder;
    auto holder = builder.OpType(name).OpName(name).IOInstanceNum(groups, {2, 2})
        .AppendAttr(nullId).AppendAttr(align).InputTensors(inputs).OutputTensors(outputs)
        .CompileInfo(&info).Deterministic(0).PlatformInfo(&platform).TilingDataSize(test.capacity)
        .Workspace(workspace).Build();
    auto *ctx = holder.GetContext();
    if (!ctx) return false;
    auto *desc = ctx->GetDynamicInputDesc(test.group, test.layer);
    if (!desc || desc->GetOriginFormat() != test.origin || desc->GetStorageFormat() != test.storage) return false;
    auto *data = ctx->GetRawTilingData();
    if (!data || !data->GetData() || data->GetCapacity() != test.capacity) return false;
    auto *bytes = reinterpret_cast<unsigned char *>(data->GetData());
    std::memset(bytes, 0xa5, test.capacity);
    ctx->SetTilingKey(99);
    auto status = optiling::TileGdnCommit(ctx);
    if (!test.valid) {
        return status == ge::GRAPH_FAILED && ctx->GetTilingKey() == 99 && data->GetDataSize() == 0 &&
            std::all_of(bytes, bytes + test.capacity, [](unsigned char b) { return b == 0xa5; });
    }
    if (status != ge::GRAPH_SUCCESS || ctx->GetTilingKey() != 0 || data->GetDataSize() != 56) return false;
    GdnCommitTiling p{};
    std::memcpy(&p, bytes, sizeof(p));
    return p.layers == 2 && p.tasks == 8 && p.channels == test.channels && p.width == test.width && p.reserved == 0;
}
} // namespace

int main(int argc, char **argv)
{
    int device = argc > 1 ? std::atoi(argv[1]) : 0;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(device) != ACL_SUCCESS) return 1;
    fe::PlatFormInfos platform;
    fe::OptionalInfos options;
    platform.Init();
    options.Init();
    auto &manager = fe::PlatformInfoManager::Instance();
    manager.InitializePlatformInfo();
    auto soc = aclrtGetSocName();
    if (!soc || (manager.GetPlatformInfos(soc, platform, options) != 0 &&
                 manager.GetPlatformInstanceByDevice(device, platform) != 0)) return 1;

    constexpr auto nd = ge::FORMAT_ND, nchw = ge::FORMAT_NCHW;
    const Case cases[] = {
        {"nd_56", true}, {"origin", false, 1, 0, nchw, nd}, {"storage", false, 1, 0, nd, nchw},
        {"both", false, 1, 0, nchw, nchw}, {"second_layer", false, 1, 1, nchw, nd},
        {"plan", false, 5, 0, nd, nchw}, {"capacity", false, 1, 0, nd, nd, 55},
        {"near_limit", true, 0, 0, nd, nd, 56, 1LL << 30, (1LL << 31) - 1},
        {"overflow", false, 0, 0, nd, nd, 56, 1LL << 30, 1LL << 31}
    };
    bool ok = true;
    for (const auto &test : cases) {
        std::cerr << "CASE " << test.name << std::endl;
        bool passed = Run(platform, test);
        std::fflush(nullptr);
        std::cerr << (passed ? "PASS " : "FAIL ") << test.name << std::endl;
        ok &= passed;
    }
    aclrtResetDevice(device);
    aclFinalize();
    return ok ? 0 : 1;
}
