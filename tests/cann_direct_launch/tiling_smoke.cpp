// Development fixture for the single dense KDA forward smoke, not an SDK tiler.
#include "tiling/context/context_builder.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::fprintf(stderr, "Usage: tiling_smoke TILING_LIBRARY SOC_INSTANCE TILING_BIN METADATA_JSON\n");
        return 1;
    }
    context_ascendc::OpTilingRegistry registry;
    if (!registry.LoadTilingLibrary(argv[1])) {
        std::fprintf(stderr, "Cannot load tiling library\n");
        return 2;
    }
    const auto tiler = registry.GetTilingFunc("ChunkKdaFwd");
    if (!tiler) {
        std::fprintf(stderr, "ChunkKdaFwd tiler is missing\n");
        return 3;
    }
    context_ascendc::ContextBuilder builder;
    builder.SetOpNameType("direct_smoke", "ChunkKdaFwd").NodeIoNum(5, 13)
        .IrInstanceNum({1, 1, 1, 1, 1, 0, 0, 0, 0, 0});
    for (int i = 0; i < 5; ++i) {
        const gert::Shape shape = i == 4 ? gert::Shape{1, 64, 1} : gert::Shape{1, 64, 1, 128};
        gert::StorageShape storage;
        storage.MutableOriginShape() = shape;
        storage.MutableStorageShape() = shape;
        builder.AddInputTd(i, i < 3 ? ge::DT_BF16 : ge::DT_FLOAT,
                           ge::FORMAT_ND, ge::FORMAT_ND, storage);
    }
    for (int i = 0; i < 13; ++i) {
        // The production tiler treats a one-element output as not exported.
        const gert::Shape shape = i == 0 ? gert::Shape{1, 64, 1, 128} :
            (i == 3 || i == 4) ? gert::Shape{1, 1, 64, 64} : gert::Shape{1};
        gert::StorageShape storage;
        storage.MutableOriginShape() = shape;
        storage.MutableStorageShape() = shape;
        builder.AddOutputTd(i, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND, storage);
    }
    // CANN 9.2 ContextBuilder's floating overload stores float, whereas this
    // production tiler reads scale as double. Preserve that exact eight-byte
    // payload in the fixture's integer slot; this is not public API conversion.
    const double scale = 0.125;
    int64_t scaleBits;
    static_assert(sizeof(scaleBits) == sizeof(scale));
    std::memcpy(&scaleBits, &scale, sizeof(scale));
    builder.AddAttr("layout", std::string("BSND")).AddAttr("scale", scaleBits)
        .AddAttr("chunk_size", int64_t(64)).AddAttr("safe_gate", false)
        .AddAttr("lower_bound", -5.0f).AddAttr("use_gate_in_kernel", false)
        .AddAttr("state_v_first", false).AddAttr("stage", int64_t(-1))
        .AddPlatformInfo(argv[2]);
    auto data = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(16);
    if (!data || !workspace) return 4;
    builder.TilingData(data.get()).Workspace(
        reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto holder = builder.BuildTilingContext();
    if (!holder) return 5;
    auto* context = holder->GetContext<gert::TilingContext>();
    if (tiler(context) != ge::GRAPH_SUCCESS) {
        std::fprintf(stderr, "Production tiler rejected smoke metadata\n");
        return 6;
    }
    auto* raw = context->GetRawTilingData();
    FILE* binary = std::fopen(argv[3], "wb");
    if (!binary) return 7;
    const bool written = std::fwrite(raw->GetData(), 1, raw->GetDataSize(), binary) == raw->GetDataSize();
    const int closeStatus = std::fclose(binary);
    if (!written || closeStatus != 0) return 8;
    FILE* metadata = std::fopen(argv[4], "w");
    if (!metadata) return 9;
    const int result = std::fprintf(metadata,
        "{\"case\":\"dense_b1_t64_h1_k128\",\"beta\":\"fp32\",\"g\":\"fp32\","
        "\"block_dim\":%u,\"tiling_key\":%" PRIu64 ",\"tiling_bytes\":%zu,\"workspace_bytes\":%zu}\n",
        context->GetBlockDim(), context->GetTilingKey(), raw->GetDataSize(), context->GetWorkspaceSizes(1)[0]);
    const int metadataCloseStatus = std::fclose(metadata);
    return result < 0 || metadataCloseStatus != 0 ? 10 : 0;
}
