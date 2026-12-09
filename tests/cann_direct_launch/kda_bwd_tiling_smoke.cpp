// Dense saved-cache KDA backward development fixture; not a public SDK plan.
#include "tiling/context/context_builder.h"
#include <cstdio>
#include <fstream>
#include <string>

int main(int argc, char** argv)
{
    if (argc != 4 && (argc != 5 || std::string(argv[4]) != "--gate-post")) return 1;
    const bool gatePost = argc == 5;
    context_ascendc::OpTilingRegistry registry;
    if (!registry.LoadTilingLibrary(argv[1])) return 2;
    const auto tiler = registry.GetTilingFunc("ChunkKdaBwd");
    if (!tiler) return 3;
    context_ascendc::ContextBuilder builder;
    builder.SetOpNameType("kda_backward_direct_smoke", "ChunkKdaBwd")
        .NodeIoNum(16, 7).IrInstanceNum({1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0});
    const gert::Shape token{1,1,64,128};
    const gert::Shape gate{1,1,64};
    const gert::Shape state{1,1,1,128,128};
    const gert::Shape matrix{1,1,64,64};
    for (int i = 0; i < 16; ++i) {
        const auto shape = i == 3 ? gate : i == 5 || i == 6 ? matrix :
            i == 11 ? state : i == 14 ? gert::Shape{1} :
            i == 15 ? gert::Shape{1,128} : token;
        gert::StorageShape storage;
        storage.MutableOriginShape() = shape;
        storage.MutableStorageShape() = shape;
        const auto type = i == 3 || i == 4 || i >= 13 ? ge::DT_FLOAT : ge::DT_BF16;
        builder.AddInputTd(i, type, ge::FORMAT_ND, ge::FORMAT_ND, storage);
    }
    for (int i = 0; i < 7; ++i) {
        const auto shape = i == 3 ? gate : i == 5 ? gert::Shape{1} :
            i == 6 ? gert::Shape{1,128} : token;
        gert::StorageShape storage;
        storage.MutableOriginShape() = shape;
        storage.MutableStorageShape() = shape;
        builder.AddOutputTd(i, i == 2 ? ge::DT_BF16 : ge::DT_FLOAT,
                            ge::FORMAT_ND, ge::FORMAT_ND, storage);
    }
    builder.AddAttr("scale", float(0.08838834764831843))
        .AddAttr("chunk_size", int64_t(64)).AddAttr("safe_gate", true)
        .AddAttr("use_gate_in_kernel", !gatePost).AddAttr("lower_bound", -0.1f)
        .AddAttr("disable_recompute", true).AddAttr("use_exp2", true)
        .AddAttr("state_v_first", false).AddAttr("defer_gate_post", gatePost)
        .AddPlatformInfo(argv[2]);
    auto data = gert::TilingData::CreateCap(16384);
    auto workspace = gert::ContinuousVector::Create<size_t>(16);
    if (!data || !workspace) return 4;
    builder.TilingData(data.get()).Workspace(
        reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto holder = builder.BuildTilingContext();
    if (!holder) return 5;
    auto* context = holder->GetContext<gert::TilingContext>();
    if (tiler(context) != ge::GRAPH_SUCCESS) return 6;
    auto* raw = context->GetRawTilingData();
    std::ofstream binary(std::string(argv[3]) + "/tiling.bin", std::ios::binary);
    binary.write(static_cast<const char*>(raw->GetData()), raw->GetDataSize());
    std::ofstream metadata(std::string(argv[3]) + "/metadata.json");
    metadata << "{\"block_dim\":" << context->GetBlockDim()
        << ",\"tiling_key\":" << context->GetTilingKey()
        << ",\"tiling_bytes\":" << raw->GetDataSize()
        << ",\"workspace_bytes\":" << context->GetWorkspaceSizes(1)[0]
        << ",\"gate_post\":" << (gatePost ? "true" : "false") << "}\n";
    if (!binary || !metadata) return 7;
    if (!gatePost) return 0;

    // Mirror the production L0 gate-post stage, using its registered tiler.
    const auto postTiler = registry.GetTilingFunc("KdaGateBwdPost");
    if (!postTiler) return 8;
    context_ascendc::ContextBuilder post;
    post.SetOpNameType("kda_backward_gate_post_smoke", "KdaGateBwdPost")
        .NodeIoNum(4, 3).IrInstanceNum({1,1,1,1,0,0});
    for (int i = 0; i < 4; ++i) {
        const auto shape = i < 2 ? token : i == 2 ? gert::Shape{1} : gert::Shape{1,128};
        gert::StorageShape storage;
        storage.MutableOriginShape() = shape;
        storage.MutableStorageShape() = shape;
        post.AddInputTd(i, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND, storage);
    }
    for (int i = 0; i < 3; ++i) {
        const auto shape = i == 0 ? token : i == 1 ? gert::Shape{1} : gert::Shape{1,128};
        gert::StorageShape storage;
        storage.MutableOriginShape() = shape;
        storage.MutableStorageShape() = shape;
        post.AddOutputTd(i, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND, storage);
    }
    post.AddAttr("chunk_size", int64_t(64)).AddAttr("safe_gate", true)
        .AddAttr("lower_bound", -0.1f).AddAttr("input_scanned", false)
        .AddPlatformInfo(argv[2]);
    auto postData = gert::TilingData::CreateCap(16384);
    auto postWorkspace = gert::ContinuousVector::Create<size_t>(16);
    if (!postData || !postWorkspace) return 9;
    post.TilingData(postData.get()).Workspace(
        reinterpret_cast<gert::ContinuousVector*>(postWorkspace.get()));
    auto postHolder = post.BuildTilingContext();
    if (!postHolder) return 10;
    auto* postContext = postHolder->GetContext<gert::TilingContext>();
    if (postTiler(postContext) != ge::GRAPH_SUCCESS) return 11;
    auto* postRaw = postContext->GetRawTilingData();
    std::ofstream postBinary(std::string(argv[3]) + "/gate-post.bin", std::ios::binary);
    postBinary.write(static_cast<const char*>(postRaw->GetData()), postRaw->GetDataSize());
    std::ofstream postMetadata(std::string(argv[3]) + "/gate-post.json");
    postMetadata << "{\"block_dim\":" << postContext->GetBlockDim()
        << ",\"tiling_key\":" << postContext->GetTilingKey()
        << ",\"tiling_bytes\":" << postRaw->GetDataSize()
        << ",\"workspace_bytes\":" << postContext->GetWorkspaceSizes(1)[0] << "}\n";
    return postBinary && postMetadata ? 0 : 12;
}
