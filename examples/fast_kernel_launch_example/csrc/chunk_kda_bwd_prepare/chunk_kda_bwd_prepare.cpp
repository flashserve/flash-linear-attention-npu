/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "op_common/log/log.h"
// GE returns an old-ABI std::string on some CANN installations. Only the
// tiler's error message needs a dtype string. Format the enum locally.
#include "graph/utils/type_utils.h"
#include "tiling_base/tiling_templates_registry.h"
namespace ge {
struct PrepareDtype {
    static std::string DataTypeToSerialString(DataType type)
    {
        return std::to_string(type);
    }
};
} // namespace ge
#pragma push_macro("TypeUtils")
#define TypeUtils PrepareDtype
#include "fla/ops/ascendc/kda/chunk_kda_bwd_prepare/op_host/op_tiling/chunk_kda_bwd_prepare_tiling_processor.h"
#pragma pop_macro("TypeUtils")
#include "../chunk_kda_bwd/chunk_kda_bwd_direct.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#include "fla/ops/ascendc/kda/chunk_kda_bwd_prepare/op_kernel/arch35/chunk_kda_bwd_prepare_cube.h"
#include "fla/ops/ascendc/kda/chunk_kda_bwd_prepare/op_kernel/arch35/chunk_kda_bwd_prepare_vector.h"
#else
#include "fla/ops/ascendc/kda/chunk_kda_bwd_prepare/op_kernel/arch22/chunk_kda_bwd_prepare_cube.h"
#include "fla/ops/ascendc/kda/chunk_kda_bwd_prepare/op_kernel/arch22/chunk_kda_bwd_prepare_vector.h"
#endif

namespace ascend_ops::kda {
namespace {
using Tiling = KDA::ChunkKdaBwdPrepareTilingData;

template <uint32_t InputLayout, bool StateVFirst>
__global__ __aicore__ void chunk_kda_bwd_prepare_kernel(
    GM_ADDR aqk, GM_ADDR vNew, GM_ADDR dO, GM_ADDR h, GM_ADDR cu,
    GM_ADDR indices, GM_ADDR dAqk, GM_ADDR dv, GM_ADDR dqRaw, bool doTokenMajor,
    GM_ADDR workspace, Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    // The A5 cube path owns its Catlass resource and its internal TPipe. Do
    // not construct a second pipe in the mixed AIC/AIV wrapper because it
    // reserves the same event IDs and can leave the cube/vector handshake
    // waiting forever. The vector path gets its own pipe below.
    (void)workspace;
    if ASCEND_IS_AIC {
        KDA::ChunkKdaBwdPrepareCube<InputLayout, StateVFirst> cube;
        cube.Init(aqk, vNew, dO, h, cu, indices, dAqk, dv, dqRaw, &tiling, doTokenMajor);
        cube.Process();
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        KDA::ChunkKdaBwdPrepareVector vector;
        vector.Init(cu, indices, dAqk, dv, dqRaw, &tiling, &pipe);
        vector.Process();
    }
#else
    AscendC::SetSysWorkspaceForce(workspace);
    auto *scratch = AscendC::GetUserWorkspace(workspace);
    if (scratch == nullptr) {
        return;
    }
    AscendC::TPipe pipe;
    if ASCEND_IS_AIC {
        KDA::ChunkKdaBwdPrepareCube<InputLayout, StateVFirst> cube;
        cube.Init(aqk, vNew, dO, h, cu, indices, dv, dqRaw, scratch, &tiling, &pipe, doTokenMajor);
        cube.Process();
    }
    if ASCEND_IS_AIV {
        KDA::ChunkKdaBwdPrepareVector vector;
        vector.Init(cu, indices, dAqk, scratch, &tiling, &pipe);
        vector.Process();
    }
#endif
}
} // namespace

Stage Prepare(const Shape &shape, const Platform &platform, const Tensor &aqk, const Tensor &vNew,
              const Tensor &dO, const Tensor &h, const Prepared &out, float scale,
              const char *layout, bool stateVFirst)
{
    const auto aqkShape = Storage(aqk);
    const auto vNewShape = Storage(vNew);
    const auto dOShape = Storage(dO);
    const auto hShape = Storage(h);
    const Metadata meta(shape);
    optiling::ChunkKdaBwdPrepareTilingContext ctx{
        "chunk_kda_bwd_prepare", &aqkShape, &vNewShape, &dOShape, &hShape, meta.cu, meta.indices,
        ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, scale, shape.chunk, stateVFirst,
        layout, platform.cores, platform.systemBytes, !platform.arch22};
    Tiling tiling{};
    optiling::ChunkKdaBwdPrepareTilingProcessor processor(ctx, tiling);
    TORCH_CHECK(processor.Process() == ge::GRAPH_SUCCESS, "chunk_kda_bwd_prepare tiling failed");
    TORCH_CHECK(tiling.inputLayout == KDA::BNSD || tiling.inputLayout == KDA::BSND ||
                tiling.inputLayout == KDA::NTD || tiling.inputLayout == KDA::TND,
                "unsupported KDA inputLayout: ", tiling.inputLayout);
    const auto blocks = processor.GetBlockDim();
    const bool doTokenMajor = ctx.doTokenMajor;
    return {processor.GetWorkspaceSize(),
            [blocks, tiling, stateVFirst, doTokenMajor, aqk, vNew, dO, h, out](const Buffers &buf) {
                Dispatch(stateVFirst, [&](auto vf) {
                    auto launch = [&](auto format) {
                        chunk_kda_bwd_prepare_kernel<format, vf><<<blocks, nullptr, buf.stream>>>(
                            Ptr(aqk), Ptr(vNew), Ptr(dO), Ptr(h), buf.cu, buf.indices,
                            Ptr(out.dAqk), Ptr(out.dv), Ptr(out.dqRaw), doTokenMajor,
                            buf.workspace, tiling);
                    };
                    switch (tiling.inputLayout) {
                        case KDA::BNSD:
                            launch(std::integral_constant<uint32_t, KDA::BNSD>{});
                            break;
                        case KDA::BSND:
                            launch(std::integral_constant<uint32_t, KDA::BSND>{});
                            break;
                        case KDA::NTD:
                            launch(std::integral_constant<uint32_t, KDA::NTD>{});
                            break;
                        case KDA::TND:
                            launch(std::integral_constant<uint32_t, KDA::TND>{});
                            break;
                        default:
                            TORCH_CHECK(false, "unsupported KDA inputLayout: ", tiling.inputLayout);
                    }
                });
            }};
}

namespace {
std::tuple<Tensor, Tensor, Tensor> ChunkKdaBwdPrepare(
    const Tensor &aqk, const Tensor &vNew, const Tensor &dO, const Tensor &h, double scale,
    const std::string &layout, int64_t chunk, bool stateVFirst, Ints cu, Ints indices)
{
    const c10::OptionalDeviceGuard guard(aqk.device());
    uint32_t format = 0;
    TORCH_CHECK(KDA::ParseLayout(layout.c_str(), format), "expected BNSD, BSND, NTD or TND");
    const bool packed = KDA::Rank3Layout(format);
    const auto v = packed ? vNew.unsqueeze(0) : vNew;
    Shape shape(v, v, chunk, cu, indices, KDA::SequenceMajorLayout(format));
    TORCH_CHECK(chunk == 64 && std::isfinite(static_cast<float>(scale)), "expected chunk_size=64 and finite scale");
    auto matrix = vNew.sizes().vec();
    matrix.back() = 64;
    const int64_t state[] = {shape.b, shape.chunks, shape.hv, 128, 128};
    Check(aqk, aqk, matrix, at::kBFloat16, "aqk");
    Check(vNew, aqk, vNew.sizes(), at::kBFloat16, "v_new");
    Check(dO, aqk, vNew.sizes(), at::kBFloat16, "d_o");
    Check(h, aqk, at::IntArrayRef(state).slice(packed), at::kBFloat16, "h");
    TORCH_CHECK(aqk.is_contiguous() && vNew.is_contiguous() && dO.is_contiguous() && h.is_contiguous(),
                "Prepare expects contiguous inputs");
    const int64_t token[] = {shape.b, shape.hv, shape.t, 128};
    const auto head = at::IntArrayRef(token).slice(packed);
    const auto fp32 = aqk.options().dtype(at::kFloat);
    matrix.assign(head.begin(), head.end());
    matrix.back() = 64;
    Prepared out{at::empty(matrix, fp32), at::empty(head, aqk.options()), at::empty(head, fp32)};
    if (!aqk.is_meta()) {
        Run("ChunkKdaBwdPrepareDirect", aqk, shape,
            {Prepare(shape, Platform{}, aqk, vNew, dO, h, out, static_cast<float>(scale),
                     layout.c_str(), stateVFirst)});
    }
    return {out.dAqk, out.dv, out.dqRaw};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_bwd_prepare(Tensor aqk, Tensor v_new, Tensor d_o, Tensor h, *, float scale, str layout, "
          "int chunk_size=64, bool state_v_first=False, int[]? cu_seqlens=None, int[]? chunk_indices=None) "
          "-> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_kda_bwd_prepare", ChunkKdaBwdPrepare);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_bwd_prepare", ChunkKdaBwdPrepare);
}
} // namespace ascend_ops::kda
