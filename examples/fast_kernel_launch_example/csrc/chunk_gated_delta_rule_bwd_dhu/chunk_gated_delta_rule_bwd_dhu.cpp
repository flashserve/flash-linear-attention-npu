/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
// Parse host tiling before kernel_operator.h introduces the device printf overload.
#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"
#include "tiling_base/tiling_templates_registry.h"
#pragma push_macro("TORCH_MODE")
#undef TORCH_MODE
// GE and PyTorch may use different std::string ABIs. Format dtype enums locally
// so the production OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON macro and its full
// arglist stay intact without crossing the std::string ABI boundary.
namespace ge {
struct DhuDtypeShim {
    static std::string DataTypeToSerialString(DataType type)
    {
        return std::to_string(type);
    }
};
} // namespace ge
#pragma push_macro("TypeUtils")
#define TypeUtils DhuDtypeShim
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_host/op_tiling/chunk_gated_delta_rule_bwd_dhu_tiling_processor.h"
#pragma pop_macro("TypeUtils")
#pragma pop_macro("TORCH_MODE")
#include "../chunk_gated_delta_rule_bwd/chunk_gated_delta_rule_bwd_direct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/chunk_gated_delta_rule_bwd_dhu.cpp"

namespace ascend_ops::gdn {
namespace {
using DhuTiling = GDN::ChunkGatedDeltaRuleBwdDhuTilingData;

ge::DataType ToGeDtype(at::ScalarType dtype)
{
    if (dtype == at::kFloat) {
        return ge::DT_FLOAT;
    }
    return dtype == at::kHalf ? ge::DT_FLOAT16 : ge::DT_BF16;
}

gert::StorageShape Storage(const Tensor &x)
{
    gert::StorageShape shape;
    for (int64_t dim : x.sizes()) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

template <class T, class Gate, int V, bool KeyGate, bool DoTokenMajor>
__global__ __aicore__ void DhuKernel(GM_ADDR q, GM_ADDR k, GM_ADDR w, GM_ADDR dO, GM_ADDR dv,
    GM_ADDR gate, GM_ADDR dht, GM_ADDR cu, GM_ADDR indices, GM_ADDR dh, GM_ADDR dh0, GM_ADDR dv2,
    GM_ADDR workspace, DhuTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::AscendCUtils::SetOverflow(1);
    AscendC::SetSysWorkspaceForce(workspace);
    GDN::ChunkGatedDeltaRuleBwdDhuKernelImpl<T, Gate, V, KeyGate, DoTokenMajor>(
        q, k, w, dO, dv, gate, dht, cu, indices, dh, dh0, dv2, AscendC::GetUserWorkspace(workspace), &tiling);
}
} // namespace

Stage Dhu(const Shape &shape, const Platform &platform, const Tensor &q, const Tensor &k, const Tensor &w,
          const Tensor &dO, const Tensor &dv, const Tensor &gate, const Tensor &dht,
          const Tensor &dh, const Tensor &dh0, const Tensor &dv2, float scale, bool useExp2, bool stateVFirst)
{
    const bool keyGate = (gate.dim() == 4);
    const auto qShape = Storage(q);
    const auto kShape = Storage(k);
    const auto wShape = Storage(w);
    const auto dOShape = Storage(dO);
    const auto dvShape = Storage(dv);
    const auto gateShape = Storage(gate);
    const gert::StorageShape cu({shape.sequences + 1}, {shape.sequences + 1});
    const gert::StorageShape ci({shape.chunks * 2}, {shape.chunks * 2});
    optiling::ChunkGatedDeltaRuleBwdDhuTilingContext ctx{
        "chunk_gated_delta_rule_bwd_dhu", &qShape, &kShape, &wShape, &dOShape, &dvShape,
        keyGate ? nullptr : &gateShape, keyGate ? &gateShape : nullptr,
        shape.counts.empty() ? nullptr : &cu, shape.counts.empty() ? nullptr : &ci,
        ToGeDtype(q.scalar_type()), ToGeDtype(gate.scalar_type()), !keyGate, keyGate, useExp2, stateVFirst,
        shape.tokenMajor ? GDN::DhuLayout::BSND : GDN::DhuLayout::BNSD,
        dh0.defined(), !platform.arch22, true, scale, static_cast<int32_t>(shape.chunk),
        platform.ubBytes, platform.cores, platform.systemBytes};
    DhuTiling tiling{};
    optiling::ChunkGatedDeltaRuleBwdDhuTilingProcessor processor(ctx, tiling);
    TORCH_CHECK(processor.Process() == ge::GRAPH_SUCCESS, "chunk_gated_delta_rule_bwd_dhu tiling failed");
    const auto blocks = processor.GetBlockDim();
    // A5 KDA may pass [B,T,H,V]. The tiler validates both orders and treats T == H as head-major.
    const bool doTokenMajor = !platform.arch22 && dO.size(1) != dv.size(1);
    const bool halfInput = (q.scalar_type() == at::kHalf);
    const bool floatGate = (gate.scalar_type() == at::kFloat);
    return {processor.GetWorkspaceSize(),
            [blocks, tiling, halfInput, floatGate, keyGate, doTokenMajor,
             q, k, w, dO, dv, gate, dht, dh, dh0, dv2](const Buffers &buf) {
                Dispatch(halfInput, [&](auto fp16) {
                    using T = std::conditional_t<fp16, half, bfloat16_t>;
                    Dispatch(floatGate, [&](auto fp32) {
                        using Gate = std::conditional_t<fp32, float, T>;
                        Dispatch(tiling.V == 256, [&](auto wide) {
                            Dispatch(keyGate, [&](auto gk) {
                                Dispatch(doTokenMajor, [&](auto isDoTokenMajor) {
                                    DhuKernel<T, Gate, wide ? 256 : 128, gk, isDoTokenMajor>
                                        <<<blocks, nullptr, buf.stream>>>(
                                            Ptr(q), Ptr(k), Ptr(w), Ptr(dO), Ptr(dv), Ptr(gate), Ptr(dht),
                                            buf.cu, buf.indices, Ptr(dh), Ptr(dh0), Ptr(dv2),
                                            buf.workspace, tiling);
                                });
                            });
                        });
                    });
                });
            }};
}

namespace {
std::tuple<Tensor, OptionalTensor, Tensor> ChunkGatedDeltaRuleBwdDhu(
    const Tensor &q, const Tensor &k, const Tensor &w, const Tensor &dO, const Tensor &dv,
    double scale, int64_t chunk, const OptionalTensor &g, const OptionalTensor &gk,
    const OptionalTensor &h0, const OptionalTensor &dht, Ints cu, Ints indices,
    bool useExp2, bool stateVFirst)
{
    const c10::OptionalDeviceGuard guard(q.device());
    Shape shape(q, dv, chunk, cu, indices, false, Chunks::PADDED);
    const auto dtype = q.scalar_type();
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, "expected FP16 or BF16");
    TORCH_CHECK(shape.v == 128 || shape.v == 256, "V must be 128 or 256");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "scale must be finite");
    Check(k, q, q.sizes(), dtype, "k");
    Check(w, q, {shape.b, shape.hv, shape.t, 128}, dtype, "w");
    Check(dO, q, dv.sizes(), dtype, "d_o");
    Check(dv, q, {shape.b, shape.hv, shape.t, shape.v}, dtype, "dv");
    TORCH_CHECK(g.has_value() != gk.has_value(), "supply exactly one of g and gK");
    TORCH_CHECK(!gk || useExp2, "gK requires use_exp2=True");
    const auto &gate = g ? *g : *gk;
    TORCH_CHECK(GateType(gate, q), "gate dtype must be FP32 or match q");
    Check(gate, q, g ? w.sizes().slice(0, 3) : w.sizes(), gate.scalar_type(), "gate");
    const int64_t state[] = {shape.sequences, shape.hv, stateVFirst ? shape.v : 128, stateVFirst ? 128 : shape.v};
    if (h0) {
        Check(*h0, q, state, dtype, "h0");
    }
    if (dht) {
        Check(*dht, q, state, dtype, "dht");
    }
    auto dh = at::empty({shape.b, shape.chunks, shape.hv, 128, shape.v}, q.options());
    auto dh0 = h0 ? at::empty(state, q.options()) : Tensor{};
    auto dv2 = at::empty(dv.sizes(), q.options());
    if (!shape.counts.empty() && cu->back() < shape.t) {
        // The kernel leaves tokens beyond the last sequence untouched.
        dv2.slice(2, cu->back(), shape.t).zero_();
    }
    if (!q.is_meta()) {
        Run("ChunkGatedDeltaRuleBwdDhuDirect", q, shape,
            {Dhu(shape, Platform{}, q.contiguous(), k.contiguous(), w.contiguous(), dO.contiguous(),
                 dv.contiguous(), gate.contiguous(), dht ? dht->contiguous() : Tensor{},
                 dh, dh0, dv2, static_cast<float>(scale), useExp2, stateVFirst)});
    }
    return {dh, h0 ? OptionalTensor(dh0) : c10::nullopt, dv2};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_gated_delta_rule_bwd_dhu(Tensor q, Tensor k, Tensor w, Tensor d_o, Tensor dv, "
          "float scale, int chunk_size, *, Tensor? g=None, Tensor? gK=None, Tensor? h0=None, Tensor? dht=None, "
          "int[]? cu_seqlens=None, int[]? chunk_indices=None, bool use_exp2=False, "
          "bool transpose_state_layout=False) -> (Tensor, Tensor?, Tensor)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_gated_delta_rule_bwd_dhu", ChunkGatedDeltaRuleBwdDhu);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_gated_delta_rule_bwd_dhu", ChunkGatedDeltaRuleBwdDhu);
}
} // namespace ascend_ops::gdn
