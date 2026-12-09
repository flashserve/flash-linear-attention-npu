// Development fixture only: no public L2 validation and no acceptance claim.
#include "tiling/context/context_builder.h"
#include "tiling/platform/platform_ascendc.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch22/stages/fwd_h/op_kernel/chunk_gated_delta_rule_fwd_h_struct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch22/stages/fwd_o/op_kernel/chunk_fwd_o_struct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch22/pipeline/wu_ho/chunk_recompute_wu_fwd_ho_struct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/operators/chunk_gated_delta_rule_fwd_h/op_kernel/chunk_gated_delta_rule_fwd_h_struct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/operators/chunk_fwd_o/op_kernel/chunk_fwd_o_struct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/gated_delta_rule_state_update_output/chunk_gated_delta_rule_state_update_output_struct.h"
#include <cinttypes>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <string>

int main(int argc, char** argv)
{
    if (argc != 5 && argc != 7) return 1;
    int64_t keyHeads = 1;
    int64_t valueHeads = 1;
    if (argc == 7) {
        const auto keyResult = std::from_chars(argv[5], argv[5] + std::strlen(argv[5]), keyHeads);
        const auto valueResult = std::from_chars(argv[6], argv[6] + std::strlen(argv[6]), valueHeads);
        if (keyResult.ec != std::errc{} || *keyResult.ptr != '\0' ||
            valueResult.ec != std::errc{} || *valueResult.ptr != '\0' ||
            keyHeads <= 0 || valueHeads <= 0 || valueHeads % keyHeads != 0 ||
            valueHeads / keyHeads > 16) return 1;
    }
    context_ascendc::OpTilingRegistry registry;
    if (!registry.LoadTilingLibrary(argv[1])) return 2;
    auto tiler = registry.GetTilingFunc("ChunkGatedDeltaRuleFwd");
    if (!tiler) return 3;
    context_ascendc::ContextBuilder builder;
    builder.SetOpNameType("gdn_direct_smoke", "ChunkGatedDeltaRuleFwd")
        .NodeIoNum(6, 4).IrInstanceNum({1, 1, 1, 1, 1, 1, 0, 0, 0, 0});
    for (int i = 0; i < 6; ++i) {
        const gert::Shape shape = i == 3 || i == 5 ? gert::Shape{1, valueHeads, 64} :
            i == 4 ? gert::Shape{1, valueHeads, 64, 64} :
            gert::Shape{1, i < 2 ? keyHeads : valueHeads, 64, 128};
        gert::StorageShape storage;
        storage.MutableOriginShape() = shape;
        storage.MutableStorageShape() = shape;
        builder.AddInputTd(i, i == 3 || i == 5 ? ge::DT_FLOAT : ge::DT_BF16,
                           ge::FORMAT_ND, ge::FORMAT_ND, storage);
    }
    for (int i = 0; i < 4; ++i) {
        const gert::Shape shape = i == 0 ? gert::Shape{1, valueHeads, 64, 128} :
            i == 1 ? gert::Shape{1} : i == 2 ? gert::Shape{1, 64, valueHeads} :
            gert::Shape{1, valueHeads, 64, 64};
        gert::StorageShape storage;
        storage.MutableOriginShape() = shape;
        storage.MutableStorageShape() = shape;
        builder.AddOutputTd(i, i == 1 || i == 2 ? ge::DT_FLOAT : ge::DT_BF16,
                            ge::FORMAT_ND, ge::FORMAT_ND, storage);
    }
    const double scale = 0.08838834764831843;
    int64_t scaleBits;
    std::memcpy(&scaleBits, &scale, sizeof(scale));
    builder.AddAttr("output_final_state", false).AddAttr("chunk_size", int64_t(64))
        .AddAttr("scale", scaleBits).AddAttr("output_g_cumsum", true)
        .AddAttr("raw_g_layout", int64_t(0)).AddAttr("qkv_layout", int64_t(0))
        .AddAttr("o_layout", int64_t(0)).AddAttr("state_v_first", false)
        .AddAttr("allow_neg_eigval", false).AddAttr("is_out_l2norm", false)
        .AddAttr("output_h", false).AddAttr("output_beta_eff", false)
        .AddPlatformInfo(argv[2]);
    auto data = gert::TilingData::CreateCap(16384);
    auto workspace = gert::ContinuousVector::Create<size_t>(16);
    builder.TilingData(data.get()).Workspace(
        reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto holder = builder.BuildTilingContext();
    if (!holder) return 4;
    auto* context = holder->GetContext<gert::TilingContext>();
    if (tiler(context) != ge::GRAPH_SUCCESS) return 5;
    auto* raw = context->GetRawTilingData();
    FILE* binary = std::fopen(argv[3], "wb");
    if (!binary) return 6;
    const bool written = std::fwrite(raw->GetData(), 1, raw->GetDataSize(), binary) == raw->GetDataSize();
    const int closed = std::fclose(binary);
    if (!written || closed != 0) return 7;
    FILE* metadata = std::fopen(argv[4], "w");
    if (!metadata) return 8;
    const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    int64_t wOffset, uOffset, hOffset, vNewOffset;
    uint32_t arch;
    if (platform.GetCurNpuArch() == NpuArch::DAV_2201) {
        arch = 2201;
        const size_t stateOffset = (sizeof(GdnMegaArch22FwdHTilingData) + 7) / 8 * 8 +
            sizeof(GDN::GdnMegaArch22FwdOTilingData);
        GDN::ChunkRecomputeWUFwdHOTrailer trailer;
        if (stateOffset + sizeof(trailer) > raw->GetDataSize()) return 10;
        std::memcpy(&trailer, static_cast<const char*>(raw->GetData()) + stateOffset, sizeof(trailer));
        wOffset = trailer.wIntermediateOffset;
        uOffset = trailer.uIntermediateOffset;
        hOffset = trailer.hIntermediateOffset;
        vNewOffset = trailer.vNewIntermediateOffset;
    } else if (platform.GetCurNpuArch() == NpuArch::DAV_3510) {
        arch = 3510;
        const size_t stateOffset = (sizeof(GdnMegaArch35FwdHTilingData) + 7) / 8 * 8 +
            sizeof(GDN::GdnMegaArch35FwdOTilingData);
        GDN::ChunkGatedDeltaRuleStateOutputTrailer trailer;
        if (stateOffset + sizeof(trailer) > raw->GetDataSize()) return 10;
        std::memcpy(&trailer, static_cast<const char*>(raw->GetData()) + stateOffset, sizeof(trailer));
        wOffset = trailer.wIntermediateOffset;
        uOffset = trailer.uIntermediateOffset;
        hOffset = trailer.hIntermediateOffset;
        vNewOffset = trailer.vNewIntermediateOffset;
    } else {
        return 11;
    }
    const int result = std::fprintf(metadata,
        "{\"npu_arch\":%u,\"key_heads\":%" PRId64 ",\"value_heads\":%" PRId64 ","
        "\"block_dim\":%u,\"tiling_key\":%" PRIu64 ",\"tiling_bytes\":%zu,\"workspace_bytes\":%zu,"
        "\"w_offset\":%" PRId64 ",\"u_offset\":%" PRId64 ",\"h_offset\":%" PRId64 ",\"v_new_offset\":%" PRId64 "}\n",
        arch, keyHeads, valueHeads, context->GetBlockDim(), context->GetTilingKey(), raw->GetDataSize(), context->GetWorkspaceSizes(1)[0],
        wOffset, uOffset, hOffset, vNewOffset);
    const int metadataClosed = std::fclose(metadata);
    return result < 0 || metadataClosed != 0 ? 9 : 0;
}
