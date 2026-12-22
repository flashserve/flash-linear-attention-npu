/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
// Parse host tiling before kernel_operator.h introduces the device printf overload.
#include "op_common/log/log.h"
#pragma push_macro("TORCH_MODE")
#undef TORCH_MODE
// GE and PyTorch may use different std::string ABIs. Keep the dtype check and
// its diagnostic without calling GE's string-returning formatter from torch.
#pragma push_macro("OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON")
#undef OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON
#define OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(node, names, types, reason) OP_LOGE(node, "%s: %s", names, reason)
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_host/op_tiling/chunk_gated_delta_rule_bwd_dhu_tiling_processor.h"
#pragma pop_macro("OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON")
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

template<class T, class Gate, int V, bool KeyGate, bool DoTokenMajor>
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

Stage Dhu(const Shape &s, const Platform &p, const Tensor &q, const Tensor &k, const Tensor &w,
          const Tensor &dO, const Tensor &dv, const Tensor &gate, const Tensor &dht,
          const Tensor &dh, const Tensor &dh0, const Tensor &dv2, float scale, bool useExp2, bool stateVFirst)
{
    const bool keyGate = gate.dim() == 4;
    const auto qs = Storage(q), ks = Storage(k), ws = Storage(w), dos = Storage(dO), dvs = Storage(dv);
    const auto gs = Storage(gate);
    const gert::StorageShape cu({s.sequences + 1}, {s.sequences + 1});
    const gert::StorageShape ci({s.chunks * 2}, {s.chunks * 2});
    optiling::ChunkGatedDeltaRuleBwdDhuTilingContext ctx{
        "chunk_gated_delta_rule_bwd_dhu", &qs, &ks, &ws, &dos, &dvs,
        keyGate ? nullptr : &gs, keyGate ? &gs : nullptr,
        s.counts.empty() ? nullptr : &cu, s.counts.empty() ? nullptr : &ci,
        ToGeDtype(q.scalar_type()), ToGeDtype(gate.scalar_type()), !keyGate, keyGate, useExp2, stateVFirst,
        s.tokenMajor ? GDN::DhuLayout::BSND : GDN::DhuLayout::BNSD,
        dh0.defined(), !p.arch22, true, scale, static_cast<int32_t>(s.chunk), p.ubBytes, p.cores, p.systemBytes};
    DhuTiling tiling{};
    optiling::ChunkGatedDeltaRuleBwdDhuTilingProcessor processor(ctx, tiling);
    TORCH_CHECK(processor.Process() == ge::GRAPH_SUCCESS, "chunk_gated_delta_rule_bwd_dhu tiling failed");
    const auto blocks = processor.GetBlockDim();
    // A5 KDA may pass [B,T,H,V]. The tiler validates both orders and treats T == H as head-major.
    const bool doTokenMajor = !p.arch22 && dO.size(1) != dv.size(1);
    const bool halfInput = q.scalar_type() == at::kHalf;
    const bool floatGate = gate.scalar_type() == at::kFloat;
    return {processor.GetWorkspaceSize(), [=,
        q = Ptr(q), k = Ptr(k), w = Ptr(w), dO = Ptr(dO), dv = Ptr(dv), gate = Ptr(gate), dht = Ptr(dht),
        dh = Ptr(dh), dh0 = Ptr(dh0), dv2 = Ptr(dv2)](const Buffers &buf) {
        Dispatch(halfInput, [&](auto fp16) {
            using T = std::conditional_t<fp16, half, bfloat16_t>;
            Dispatch(floatGate, [&](auto fp32) {
                using Gate = std::conditional_t<fp32, float, T>;
                Dispatch(tiling.V == 256, [&](auto wide) {
                    Dispatch(keyGate, [&](auto gk) {
                        Dispatch(doTokenMajor, [&](auto tm) {
                            DhuKernel<T, Gate, wide ? 256 : 128, gk, tm><<<blocks, nullptr, buf.stream>>>(
                                q, k, w, dO, dv, gate, dht,
                                buf.cu, buf.indices, dh, dh0, dv2, buf.workspace, tiling);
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
    Shape s(q, dv, chunk, cu, indices, false, Chunks::Padded);
    const auto dtype = q.scalar_type();
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, "expected FP16 or BF16");
    TORCH_CHECK(s.v == 128 || s.v == 256, "V must be 128 or 256");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "scale must be finite");
    Check(k, q, q.sizes(), dtype, "k");
    Check(w, q, {s.b, s.hv, s.t, 128}, dtype, "w");
    Check(dO, q, dv.sizes(), dtype, "d_o");
    Check(dv, q, {s.b, s.hv, s.t, s.v}, dtype, "dv");
    TORCH_CHECK(g.has_value() != gk.has_value(), "supply exactly one of g and gK");
    TORCH_CHECK(!gk || useExp2, "gK requires use_exp2=True");
    const auto &gate = g ? *g : *gk;
    TORCH_CHECK(GateType(gate, q), "gate dtype must be FP32 or match q");
    Check(gate, q, g ? w.sizes().slice(0, 3) : w.sizes(), gate.scalar_type(), "gate");
    const int64_t state[] = {s.sequences, s.hv, stateVFirst ? s.v : 128, stateVFirst ? 128 : s.v};
    if (h0) {
        Check(*h0, q, state, dtype, "h0");
    }
    if (dht) {
        Check(*dht, q, state, dtype, "dht");
    }
    auto dh = at::empty({s.b, s.chunks, s.hv, 128, s.v}, q.options());
    auto dh0 = h0 ? at::empty(state, q.options()) : Tensor{};
    auto dv2 = at::empty(dv.sizes(), q.options());
    if (!s.counts.empty() && cu->back() < s.t) {
        // The kernel leaves tokens beyond the last sequence untouched.
        dv2.slice(2, cu->back(), s.t).zero_();
    }
    if (!q.is_meta()) {
        Run("ChunkGatedDeltaRuleBwdDhuDirect", q, s,
            {Dhu(s, Platform{}, q.contiguous(), k.contiguous(), w.contiguous(), dO.contiguous(),
                 dv.contiguous(), gate.contiguous(), dht ? dht->contiguous() : Tensor{},
                 dh, dh0, dv2, scale, useExp2, stateVFirst)});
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
