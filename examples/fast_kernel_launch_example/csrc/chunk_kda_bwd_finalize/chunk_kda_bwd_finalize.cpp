/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "op_common/log/log.h"
#include "fla/ops/ascendc/kda/chunk_kda_bwd_finalize/op_host/op_tiling/chunk_kda_bwd_finalize_tiling_processor.h"
#include "../chunk_kda_bwd/chunk_kda_bwd_direct.h"
#include "chunk_kda_bwd_finalize_kernel.h"

namespace ascend_ops::kda {
namespace {
size_t ScheduleA2(const KDA::ChunkKdaBwdFinalizeTilingData &t, KDA::Arch22::FinalizeTilingData &a2,
                  uint32_t blocks, size_t systemBytes)
{
    // Same two-head work items as TilingFinalizeArch22. A2 stores the gate and
    // bias partials together, after one scratch region per active core.
    using namespace KDA::Arch22;
    a2 = {t.B, t.NV, t.T, t.totalChunkNum, blocks, t.isVariable, t.outputTokenMajor, t.hasQkL2Norm,
          t.qkTokenMajor, t.vTokenMajor, t.rawTokenMajor, t.gateOutputTokenMajor, t.betaMode, t.scale,
          t.lowerBound, static_cast<uint64_t>(blocks) * WS_CORE_BYTES};
    return systemBytes + a2.partialOffset + t.totalChunkNum * t.NV * PARTIAL_FLOATS * sizeof(float);
}
} // namespace

Stage Finalize(const Shape &shape, const Platform &platform, const FinalizeInputs &in, const Gradients &out,
               float scale, float lowerBound, bool sigmoid, bool allowNeg, Layout layout, bool outputTokenMajor)
{
    TORCH_CHECK(platform.arch22 || !sigmoid, "A5 does not support beta sigmoid backward");
    const auto qShape = Storage(in.q);
    const auto kShape = Storage(in.k);
    const auto vShape = Storage(in.v);
    const auto gkShape = Storage(in.gk);
    const auto betaShape = Storage(in.beta);
    const auto akkShape = Storage(in.akk);
    const auto hShape = Storage(in.h);
    const auto dhShape = Storage(in.dh);
    const auto dvShape = Storage(in.dvScan);
    const auto qRstdShape = Storage(in.qRstd);
    const auto kRstdShape = Storage(in.kRstd);
    const Metadata meta(shape);
    optiling::ChunkKdaBwdFinalizeTilingContext ctx{
        "chunk_kda_bwd_finalize", &qShape, &kShape, &vShape, &gkShape, &betaShape, &akkShape,
        &hShape, &dhShape, &dvShape,
        in.qRstd.defined() ? &qRstdShape : nullptr, in.kRstd.defined() ? &kRstdShape : nullptr,
        meta.cu, meta.indices, scale, lowerBound, shape.chunk, true, true, true, false,
        platform.cores, platform.systemBytes};
    KDA::ChunkKdaBwdFinalizeTilingData t{};
    optiling::ChunkKdaBwdFinalizeTilingProcessor processor(ctx, t);
    TORCH_CHECK(processor.Process() == ge::GRAPH_SUCCESS, "chunk_kda_bwd_finalize tiling failed");
    t.qkTokenMajor = layout.tokenMajor && !layout.qkHead;
    t.vTokenMajor = layout.tokenMajor;
    t.rawTokenMajor = layout.rawTokenMajor;
    t.outputTokenMajor = outputTokenMajor;
    t.gateOutputTokenMajor = layout.mixed || outputTokenMajor;
    t.betaMode = sigmoid ? (allowNeg ? 2 : 1) : 0;
    const auto blocks = processor.GetBlockDim();
    FinalizeTiling tiling{t};
    const auto bytes = platform.arch22
        ? ScheduleA2(t, tiling.a2, blocks, platform.systemBytes)
        : processor.GetWorkspaceSize();
    FinalizeArgs args{
        Ptr(in.q), Ptr(in.k), Ptr(in.v), Ptr(in.gk), Ptr(in.rawG), Ptr(in.beta), Ptr(in.aLog), Ptr(in.dtBias),
        Ptr(in.akk), Ptr(in.vNew), Ptr(in.h), Ptr(in.dh), Ptr(in.dvScan), Ptr(in.dAqk), Ptr(in.dqRaw),
        Ptr(in.qRstd), Ptr(in.kRstd), Ptr(out.dq), Ptr(out.dk), Ptr(out.dv), Ptr(out.dBeta), Ptr(out.dG),
        Ptr(out.dA), Ptr(out.dBias)};
    const bool floatGate = (in.rawG.scalar_type() == at::kFloat);
    const bool floatDBeta = (out.dBeta.scalar_type() == at::kFloat);
    return {bytes, [args, tiling, blocks, floatGate, floatDBeta, in, out](const Buffers &buf) mutable {
        (void)in;
        (void)out;
        args.cu = buf.cu;
        args.indices = buf.indices;
        args.workspace = buf.workspace;
        Dispatch(floatGate, [&](auto isFloatGate) {
            using Gate = std::conditional_t<isFloatGate, float, bfloat16_t>;
            Dispatch(floatDBeta, [&](auto isFloatDBeta) {
                using DBeta = std::conditional_t<isFloatDBeta, float, bfloat16_t>;
                LaunchFinalize<Gate, DBeta>(args, tiling, blocks, buf.stream);
            });
        });
    }};
}

namespace {
using Result = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>;

Result ChunkKdaBwdFinalize(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &gk, const Tensor &rawG, const Tensor &beta,
    const Tensor &aLog, const Tensor &dtBias, const Tensor &akk, const Tensor &vNew, const Tensor &h,
    const Tensor &dh, const Tensor &dvScan, const Tensor &dAqk, const Tensor &dqRaw, double scale, double lowerBound,
    int64_t chunk, bool safeGate, bool useGate, bool useExp2, bool stateVFirst, const OptionalTensor &qRstd,
    const OptionalTensor &kRstd, Ints cu, Ints indices, bool sigmoid, bool allowNeg,
    const c10::optional<std::string> &outputLayout)
{
    const c10::OptionalDeviceGuard guard(q.device());
    CheckOptions(scale, lowerBound, chunk, safeGate, useGate, useExp2, stateVFirst, sigmoid, allowNeg, qRstd, kRstd);
    const bool packed = q.dim() == 3;
    const auto layout = outputLayout.value_or(packed ? "NTD" : "BNSD");
    TORCH_CHECK(packed ? (layout == "NTD" || layout == "TND") : (layout == "BNSD" || layout == "BSND"),
                "output_layout must match q rank");
    const bool tm = layout == "BSND" || layout == "TND";
    const auto batch = packed ? q.unsqueeze(0) : q;
    Shape s(batch, batch, chunk, cu, indices);
    const int64_t state[] = {s.b, s.chunks, s.hv, 128, 128};
    const int64_t matrix[] = {s.b, s.hv, s.t, 64};
    const auto scalar = q.sizes().slice(0, q.dim() - 1);
    for (const auto &x : {q, k, v, vNew, dvScan}) {
        Require(x, q, q.sizes(), at::kBFloat16, "q/k/v/v_new/dv_scan");
    }
    Require(gk, q, q.sizes(), at::kFloat, "gk");
    Require(dqRaw, q, q.sizes(), at::kFloat, "dq_raw");
    Require(akk, q, at::IntArrayRef(matrix).slice(packed), at::kBFloat16, "akk");
    Require(dAqk, q, akk.sizes(), at::kFloat, "d_aqk");
    Require(h, q, at::IntArrayRef(state).slice(packed), at::kBFloat16, "h");
    Require(dh, q, h.sizes(), at::kBFloat16, "dh");
    TORCH_CHECK(GateType(rawG, q) && GateType(beta, q), "raw_g and beta must be BF16 or FP32");
    Require(rawG, q, q.sizes(), rawG.scalar_type(), "raw_g");
    Require(beta, q, scalar, sigmoid ? at::kFloat : beta.scalar_type(), "beta");
    Require(aLog, q, aLog.sizes(), at::kFloat, "a_log");
    Require(dtBias, q, dtBias.sizes(), at::kFloat, "dt_bias");
    TORCH_CHECK(aLog.numel() == s.hv && dtBias.numel() == s.hv * 128, "expected H and H*128 gate parameters");
    if (qRstd) {
        Require(*qRstd, q, scalar, at::kFloat, "q_rstd");
        Require(*kRstd, q, scalar, at::kFloat, "k_rstd");
    }
    auto dims = q.sizes().vec();
    if (tm) {
        std::swap(dims[packed ? 0 : 1], dims[packed ? 1 : 2]);
    }
    auto empty = [&]() { return at::empty(dims, q.options()); };
    Gradients out{empty(), empty(), empty(), at::empty(at::IntArrayRef(dims).slice(0, dims.size() - 1), beta.options()),
                  at::empty(dims, rawG.options()), at::empty_like(aLog), at::empty_like(dtBias)};
    if (!q.is_meta()) {
        FinalizeInputs in{q, k, v, gk, rawG, beta, aLog, dtBias, akk, vNew, h, dh, dvScan, dAqk, dqRaw,
                          qRstd.value_or(Tensor{}), kRstd.value_or(Tensor{})};
        Run("ChunkKdaBwdFinalizeDirect", q, s,
            {Finalize(s, Platform{}, in, out, scale, lowerBound, sigmoid, allowNeg, {}, tm)});
    }
    return {out.dq, out.dk, out.dv, out.dBeta, out.dG, out.dA, out.dBias};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_kda_bwd_finalize(Tensor q, Tensor k, Tensor v, Tensor gk, Tensor raw_g, Tensor beta, "
          "Tensor a_log, Tensor dt_bias, Tensor akk, Tensor v_new, Tensor h, Tensor dh, Tensor dv_scan, "
          "Tensor d_aqk, Tensor dq_raw, *, float scale, float lower_bound=-5., int chunk_size=64, "
          "bool safe_gate=True, bool use_gate_in_kernel=True, bool use_exp2=True, bool state_v_first=False, "
          "Tensor? q_rstd=None, Tensor? k_rstd=None, int[]? cu_seqlens=None, int[]? chunk_indices=None, "
          "bool use_beta_sigmoid_in_kernel=False, bool allow_neg_eigval=False, str? output_layout=None) "
          "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_kda_bwd_finalize", ChunkKdaBwdFinalize);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_kda_bwd_finalize", ChunkKdaBwdFinalize);
}
} // namespace ascend_ops::kda
