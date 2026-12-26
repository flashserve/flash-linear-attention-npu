/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"
#include "tiling_base/tiling_templates_registry.h"
#pragma push_macro("TORCH_MODE")
#undef TORCH_MODE
// GE and PyTorch may use different std::string ABIs. Format dtype enums locally
// so the production OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON macro and its full
// arglist stay intact without crossing the std::string ABI boundary.
namespace ge {
struct RecomputeDtypeShim {
    static std::string DataTypeToSerialString(DataType type)
    {
        return std::to_string(type);
    }
};
} // namespace ge
#pragma push_macro("TypeUtils")
#define TypeUtils RecomputeDtypeShim
#include "fla/ops/ascendc/kda/chunk_kda_bwd_recompute/op_host/chunk_kda_bwd_recompute_tiling_processor.h"
#pragma pop_macro("TypeUtils")
#pragma pop_macro("TORCH_MODE")
#include "../chunk_kda_bwd/chunk_kda_bwd_direct.h"
#include "fla/ops/ascendc/kda/chunk_kda_bwd_recompute/op_kernel/chunk_kda_bwd_recompute.cpp"

namespace ascend_ops::kda {
namespace {
using Tiling = KDA::ChunkKdaBwdRecomputeTilingData;

template <class Gate, class Beta>
__global__ __aicore__ void RecomputeKernel(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR a, GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR cu, GM_ADDR indices, GM_ADDR w, GM_ADDR u,
    GM_ADDR qg, GM_ADDR kg, GM_ADDR gk, GM_ADDR workspace, Tiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::AscendCUtils::SetOverflow(1);
    AscendC::SetSysWorkspaceForce(workspace);
    auto *user = AscendC::GetUserWorkspace(workspace);
    KDA::ChunkKdaBwdRecomputeKernelImpl<bfloat16_t, Gate, Beta>(
        q, k, v, g, beta, a, aLog, dtBias, cu, indices, w, u, qg, kg, gk, user ? user : workspace, &tiling);
}
} // namespace

Stage Recompute(const Shape &shape, const Platform &platform, const Tensor &q, const Tensor &k, const Tensor &v,
                const Tensor &g, const Tensor &beta, const Tensor &a, const Tensor &aLog, const Tensor &dtBias,
                const Recomputed &out, float lowerBound, bool useGate, bool useExp2, Layout layout)
{
    const auto qShape = Storage(layout.mixed ? out.gk : q);
    const auto vShape = Storage(out.gk);
    const auto betaShape = Storage(beta);
    const auto aShape = Storage(a);
    const auto aLogShape = Storage(aLog);
    const auto dtBiasShape = Storage(dtBias);
    const Metadata meta(shape);
    const auto *cu = meta.cu ? shape.metadata.data() : nullptr;
    const bool floatGate = (g.scalar_type() == at::kFloat);
    const bool floatBeta = (beta.scalar_type() == at::kFloat);
    optiling::ChunkKdaBwdRecomputeTilingContext ctx{
        "chunk_kda_bwd_recompute", &qShape, &qShape, &vShape, &vShape, &betaShape, &aShape,
        aLog.defined() ? &aLogShape : nullptr, dtBias.defined() ? &dtBiasShape : nullptr,
        meta.cu, meta.indices, cu, cu ? cu + shape.sequences + 1 : nullptr,
        floatGate ? ge::DT_FLOAT : ge::DT_BF16, floatBeta ? ge::DT_FLOAT : ge::DT_BF16,
        shape.chunk, useGate, useExp2, lowerBound, platform.ubBytes, platform.systemBytes, !platform.arch22};
    Tiling tiling{};
    optiling::ChunkKdaBwdRecomputeTilingProcessor processor(ctx, tiling);
    TORCH_CHECK(processor.Process() == ge::GRAPH_SUCCESS, "chunk_kda_bwd_recompute tiling failed");
    // Match Recompute's model_layout, qk token-major and v token-major bits.
    const bool qkTokenMajor = layout.tokenMajor && !layout.qkHead;
    tiling.reserved = layout.mixed ? (1 | (qkTokenMajor ? 2 : 0) | (layout.tokenMajor ? 4 : 0)) : 0;
    const auto group = platform.arch22 ? KDA::RECOMPUTE_HEADS_PER_GROUP : 1U;
    const auto heads = (shape.hv + group - 1) / group;
    const auto blocks = std::min<int64_t>(platform.cores, tiling.chunkNum * heads);
    tiling.usedAic = blocks;
    return {processor.GetWorkspaceSize(blocks),
            [blocks, tiling, floatGate, floatBeta,
             q, k, v, g, beta, a, aLog, dtBias, out](const Buffers &buf) {
                Dispatch(floatGate, [&](auto isFloatGate) {
                    using Gate = std::conditional_t<isFloatGate, float, bfloat16_t>;
                    Dispatch(floatBeta, [&](auto isFloatBeta) {
                        using Beta = std::conditional_t<isFloatBeta, float, bfloat16_t>;
                        RecomputeKernel<Gate, Beta><<<blocks, nullptr, buf.stream>>>(
                            Ptr(q), Ptr(k), Ptr(v), Ptr(g), Ptr(beta), Ptr(a), Ptr(aLog), Ptr(dtBias),
                            buf.cu, buf.indices, Ptr(out.w), Ptr(out.u), Ptr(out.qg), Ptr(out.kg), Ptr(out.gk),
                            buf.workspace, tiling);
                    });
                });
            }};
}

namespace {
std::tuple<OptionalTensor, Tensor, Tensor, Tensor, Tensor> ChunkKdaBwdRecompute(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta, const Tensor &a,
    int64_t chunk, const OptionalTensor &aLog, const OptionalTensor &dtBias, Ints cu, Ints indices,
    bool useGate, bool useExp2, double lowerBound, const std::string &layout)
{
    const c10::OptionalDeviceGuard guard(q.device());
    TORCH_CHECK(layout == "BNSD" || layout == "NTD", "input_layout must be BNSD or NTD");
    Shape shape(q, v, chunk, cu, indices);
    TORCH_CHECK(chunk == 64 && shape.v == 128, "expected chunk_size=64 and V=128");
    TORCH_CHECK(std::isfinite(static_cast<float>(lowerBound)), "lower_bound must be finite");
    Check(q, q, q.sizes(), at::kBFloat16, "q");
    Check(k, q, q.sizes(), at::kBFloat16, "k");
    Check(v, q, v.sizes(), at::kBFloat16, "v");
    TORCH_CHECK(GateType(g, q) && GateType(beta, q), "g and beta must be BF16 or FP32");
    Check(g, q, v.sizes(), g.scalar_type(), "g");
    Check(beta, q, {shape.b, shape.hv, shape.t}, beta.scalar_type(), "beta");
    Check(a, q, {shape.b, shape.hv, shape.t, chunk}, at::kBFloat16, "a");
    TORCH_CHECK(!useGate || aLog, "use_gate_in_kernel requires A_log");
    if (aLog) {
        Check(*aLog, q, {shape.hv}, at::kFloat, "A_log");
    }
    if (dtBias) {
        Check(*dtBias, q, {shape.hv, 128}, at::kFloat, "dt_bias");
    }
    // The kernel still uses the gk buffer as scratch when the public result is None.
    auto empty = [&]() { return at::empty(v.sizes(), v.options()); };
    Recomputed out{at::empty(v.sizes(), v.options().dtype(at::kFloat)), empty(), empty(), empty(), empty()};
    if (!q.is_meta()) {
        Run("ChunkKdaBwdRecomputeDirect", q, shape,
            {Recompute(shape, Platform{}, q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(),
                       beta.contiguous(), a.contiguous(), aLog ? aLog->contiguous() : Tensor{},
                       dtBias ? dtBias->contiguous() : Tensor{}, out, static_cast<float>(lowerBound),
                       useGate, useExp2, {})});
    }
    return {useGate ? OptionalTensor(out.gk) : c10::nullopt, out.w, out.u, out.qg, out.kg};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_bwd_recompute(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor a, "
          "int chunk_size, *, Tensor? A_log=None, Tensor? dt_bias=None, int[]? cu_seqlens=None, "
          "int[]? chunk_indices=None, bool use_gate_in_kernel=True, bool use_exp2=True, "
          "float lower_bound=-5., str input_layout='BNSD') -> (Tensor?, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_kda_bwd_recompute", ChunkKdaBwdRecompute);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_bwd_recompute", ChunkKdaBwdRecompute);
}
} // namespace ascend_ops::kda
