// Development fixture for one dense BF16 GDN backward chain. Not an SDK plan.
#include "tiling/context/context_builder.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using context_ascendc::ContextBuilder;

static void Input(ContextBuilder& builder, int index, const gert::Shape& shape,
                  ge::DataType dtype = ge::DT_BF16)
{
    gert::StorageShape storage;
    storage.MutableOriginShape() = shape;
    storage.MutableStorageShape() = shape;
    builder.AddInputTd(index, dtype, ge::FORMAT_ND, ge::FORMAT_ND, storage);
}

static void Output(ContextBuilder& builder, int index, const gert::Shape& shape,
                   ge::DataType dtype = ge::DT_BF16)
{
    gert::StorageShape storage;
    storage.MutableOriginShape() = shape;
    storage.MutableStorageShape() = shape;
    builder.AddOutputTd(index, dtype, ge::FORMAT_ND, ge::FORMAT_ND, storage);
}

int main(int argc, char** argv)
{
    if (argc != 4) return 1;
    context_ascendc::OpTilingRegistry registry;
    if (!registry.LoadTilingLibrary(argv[1])) return 2;
    const gert::Shape token{1, 1, 64, 128};
    const gert::Shape gate{1, 1, 64};
    const gert::Shape state{1, 1, 1, 128, 128};
    const gert::Shape matrix{1, 1, 64, 64};
    const double scale = 0.08838834764831843;
    int64_t scaleBits;
    std::memcpy(&scaleBits, &scale, sizeof(scale));
    const std::string names[] = {"ChunkGdnBwdIntra", "ChunkFwdH",
        "ChunkGatedDeltaRuleBwdDhu", "ChunkGatedDeltaRuleBwdFinalize"};
    std::ofstream metadata(std::string(argv[3]) + "/metadata.json");
    metadata << "[\n";
    for (int stage = 0; stage < 4; ++stage) {
        auto tiler = registry.GetTilingFunc(names[stage].c_str());
        if (!tiler) return 3;
        ContextBuilder builder;
        builder.SetOpNameType("gdn_backward_direct_smoke", names[stage].c_str());
        if (stage == 0) {
            builder.NodeIoNum(7, 3).IrInstanceNum({1,1,1,1,1,1,1,0,0});
            for (int i = 0; i < 7; ++i) {
                Input(builder, i, i == 3 || i == 4 ? gate : i == 5 ? matrix : token,
                      i == 3 || i == 4 ? ge::DT_FLOAT : ge::DT_BF16);
            }
            for (int i = 0; i < 3; ++i) Output(builder, i, token);
            builder.AddAttr("scale", scaleBits).AddAttr("chunk_size", int64_t(64))
                .AddAttr("use_exp2", false).AddAttr("layout", std::string("BNSD"));
        } else if (stage == 1) {
            builder.NodeIoNum(4, 2).IrInstanceNum({1,1,1,1,0,0,0,0});
            for (int i = 0; i < 3; ++i) Input(builder, i, token);
            Input(builder, 3, gate, ge::DT_FLOAT);
            Output(builder, 0, state);
            Output(builder, 1, token);
            builder.AddAttr("output_final_state", false).AddAttr("chunk_size", int64_t(64))
                .AddAttr("save_new_value", true).AddAttr("use_exp2", false)
                .AddAttr("state_v_first", false).AddAttr("logical_batch", int64_t(1))
                .AddAttr("logical_seqlen", int64_t(64)).AddAttr("logical_k_heads", int64_t(1))
                .AddAttr("logical_v_heads", int64_t(1)).AddAttr("logical_k_dim", int64_t(128))
                .AddAttr("logical_v_dim", int64_t(128))
                .AddAttr("seq_chunk_counts", std::vector<int64_t>{})
                .AddAttr("layout", std::string("BNSD"));
        } else if (stage == 2) {
            builder.NodeIoNum(6, 3).IrInstanceNum({1,1,1,1,1,1,0,0,0,0,0});
            for (int i = 0; i < 5; ++i) Input(builder, i, token);
            Input(builder, 5, gate, ge::DT_FLOAT);
            Output(builder, 0, state);
            Output(builder, 1, gert::Shape{1,1,128,128});
            Output(builder, 2, token);
            builder.AddAttr("scale", scaleBits).AddAttr("chunk_size", int64_t(64))
                .AddAttr("use_exp2", false).AddAttr("state_v_first", false)
                .AddAttr("layout", std::string("BNSD"));
        } else {
            builder.NodeIoNum(11, 5).IrInstanceNum({1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0});
            for (int i = 0; i < 11; ++i) {
                Input(builder, i, i == 6 || i == 7 ? gate :
                      i == 8 || i == 9 ? state : i == 10 ? matrix : token,
                      i == 6 || i == 7 ? ge::DT_FLOAT : ge::DT_BF16);
            }
            for (int i = 0; i < 5; ++i) Output(builder, i, i < 3 ? token : gate,
                                             i < 3 ? ge::DT_BF16 : ge::DT_FLOAT);
            builder.AddAttr("scale", scaleBits).AddAttr("chunk_size", int64_t(64))
                .AddAttr("use_qk_l2norm_in_kernel", false)
                .AddAttr("use_beta_sigmoid_in_kernel", false)
                .AddAttr("use_gate_in_kernel", false).AddAttr("state_v_first", false)
                .AddAttr("use_exp2", false).AddAttr("layout", std::string("BNSD"));
        }
        builder.AddPlatformInfo(argv[2]);
        auto data = gert::TilingData::CreateCap(16384);
        auto workspace = gert::ContinuousVector::Create<size_t>(16);
        builder.TilingData(data.get()).Workspace(
            reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
        auto holder = builder.BuildTilingContext();
        if (!holder) return 4;
        auto* context = holder->GetContext<gert::TilingContext>();
        if (tiler(context) != ge::GRAPH_SUCCESS) {
            std::fprintf(stderr, "%s tiling failed\n", names[stage].c_str());
            return 5;
        }
        auto* raw = context->GetRawTilingData();
        std::ofstream binary(std::string(argv[3]) + "/" + names[stage] + ".bin", std::ios::binary);
        binary.write(static_cast<const char*>(raw->GetData()), raw->GetDataSize());
        if (!binary) return 6;
        metadata << (stage ? ",\n" : "") << "{\"stage\":\"" << names[stage] << "\","
            << "\"block_dim\":" << context->GetBlockDim() << ","
            << "\"tiling_key\":" << context->GetTilingKey() << ","
            << "\"tiling_bytes\":" << raw->GetDataSize() << ","
            << "\"workspace_bytes\":" << context->GetWorkspaceSizes(1)[0] << "}";
    }
    metadata << "\n]\n";
    return metadata ? 0 : 7;
}
