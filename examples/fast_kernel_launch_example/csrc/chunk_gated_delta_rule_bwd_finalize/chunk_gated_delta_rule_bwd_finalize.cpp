/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "../chunk_gated_delta_rule_bwd/chunk_gated_delta_rule_bwd_direct.h"
#include "chunk_gated_delta_rule_bwd_finalize_kernel.cpp"
#ifndef __NPU_ARCH__
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/arch22/chunk_gated_delta_rule_bwd_finalize_workspace.h"
#endif

namespace ascend_ops::gdn {
namespace {
using FinalizeTiling = GDN::ChunkGatedDeltaRuleBwdFinalizeTilingData;

constexpr int64_t A5_CHUNK_SIZE = 64;
constexpr int64_t A5_HEAD_DIM = 128;
constexpr int64_t A5_MAX_GROUP_HEADS = 4;
constexpr size_t A5_WORKSPACE_BUFFER_COUNT = 8;
constexpr size_t A5_WORKSPACE_REGION_COUNT = 7;

// During the device pass A2FinalizeWorkspaceLayout is device-only.
size_t Schedule(FinalizeTiling &t, const Platform &p, bool fp32, uint32_t &blocks);
#ifndef __NPU_ARCH__
size_t Schedule(FinalizeTiling &t, const Platform &p, bool fp32, uint32_t &blocks)
{
    if (p.arch22) {
        t.taskGroupSize = t.headGroupNum = 1;
        t.taskNum = t.totalChunkNum;
        blocks = std::min<int64_t>(p.cores, t.taskNum);
        return GDN::A2FinalizeWorkspaceLayout(t, blocks, fp32).totalBytes;
    }

    TORCH_CHECK(t.chunkSize == A5_CHUNK_SIZE && t.V == A5_HEAD_DIM,
                "A5 Finalize requires chunk_size=64 and V=128");
    const int64_t cores = std::min(p.cores, p.vectorCores);
    const int64_t tasks = t.totalChunkNum * t.HK;
    // A5 keeps all value heads of one key head in the same logical task.
    int64_t groups = std::min<int64_t>(A5_MAX_GROUP_HEADS / t.headRatio, (tasks + cores - 1) / cores);
    while (groups > 1 && t.HK % groups != 0) {
        --groups;
    }
    t.taskGroupSize = groups ? groups * t.headRatio : A5_MAX_GROUP_HEADS;
    t.headGroupNum = groups ? t.HK / groups : t.HK;
    t.taskNum = t.totalChunkNum * t.headGroupNum;
    blocks = std::min(cores, t.taskNum);
    const size_t region = A5_WORKSPACE_BUFFER_COUNT * t.chunkSize * t.K * sizeof(uint16_t);
    const size_t extra = t.headRatio > A5_MAX_GROUP_HEADS ? 2 * GDN::GVA_ACC_CORE_BYTES : 0;
    return blocks * (A5_WORKSPACE_REGION_COUNT * region + extra);
}
#endif
} // namespace

Stage Finalize(const Shape &s, const Platform &p, const FinalizeInputs &in, const Gradients &out,
               float scale, bool norm, bool sigmoid, bool stateVFirst, bool useExp2)
{
    FinalizeTiling t{};
    t.B = s.b;
    t.HK = s.hk;
    t.HV = s.hv;
    t.T = s.t;
    t.K = 128;
    t.V = s.v;
    t.chunkSize = s.chunk;
    t.isVariable = !s.counts.empty();
    t.chunkNumForT = t.isVariable ? 0 : s.chunks;
    t.totalChunkNum = s.b * s.chunks;
    t.seqNum = s.sequences;
    t.stateVFirst = stateVFirst;
    t.headRatio = s.hv / s.hk;
    t.layout = s.tokenMajor ? GDN::FinalizeLayout::BSND : GDN::FinalizeLayout::BNSD;
    t.scale = scale;
    const bool gateFp32 = in.g.scalar_type() == at::kFloat;
    const bool mhaOwner = p.arch22 && s.hv == s.hk && s.v == 128 && s.chunk == 64;
    uint32_t blocks = 0;
    const size_t bytes = p.systemBytes + Schedule(t, p, gateFp32, blocks);
    return {bytes, [t, blocks, gateFp32, norm, sigmoid, useExp2, mhaOwner, in, out](const Buffers &buf) {
        Dispatch(gateFp32, [&](auto fp32) {
            Dispatch(norm, [&](auto l2) {
                Dispatch(sigmoid, [&](auto sig) {
                    Dispatch(useExp2, [&](auto exp2) {
                        Dispatch(mhaOwner, [&](auto owner) {
                            chunk_gated_delta_rule_bwd_finalize<TPL_BF16, fp32 ? TPL_FP32 : TPL_BF16,
                                l2, sig, exp2, owner><<<blocks, nullptr, buf.stream>>>(
                                Ptr(in.q), Ptr(in.k), Ptr(in.v), Ptr(in.vNew), Ptr(in.dO), Ptr(in.du),
                                Ptr(in.g), Ptr(in.beta), Ptr(in.h), Ptr(in.dh), Ptr(in.a),
                                Ptr(in.qRstd), Ptr(in.kRstd), Ptr(in.betaRaw),
                                buf.cu, buf.indices, Ptr(out.dq), Ptr(out.dk), Ptr(out.dv),
                                Ptr(out.dBeta), Ptr(out.dG), buf.workspace, t);
                        });
                    });
                });
            });
        });
    }};
}

namespace {
std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> ChunkGatedDeltaRuleBwdFinalize(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &vNew, const Tensor &dO,
    const Tensor &du, const Tensor &g, const Tensor &beta, const Tensor &h, const Tensor &dh,
    const Tensor &a, const OptionalTensor &qRstd, const OptionalTensor &kRstd, const OptionalTensor &betaRaw,
    Ints cu, Ints indices, c10::optional<double> scale, int64_t chunk,
    bool norm, bool sigmoid, bool useGate, bool stateVFirst, bool useExp2)
{
    const c10::OptionalDeviceGuard guard(q.device());
    TORCH_CHECK(!useGate, "use_gate_in_kernel=True is unsupported");
    Shape s(q, v, chunk, cu, indices, false, Chunks::PERMUTED);
    const float factor = scale.value_or(1.0 / std::sqrt(128.0));
    TORCH_CHECK(std::isfinite(factor), "scale must be finite");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && (s.v == 128 || s.v == 256) && s.hv / s.hk <= 16,
                "expected BF16, V=128 or 256 and HV/HK <= 16");
    Check(k, q, q.sizes(), at::kBFloat16, "k");
    for (const auto &x : {v, vNew, dO, du}) {
        Check(x, q, v.sizes(), at::kBFloat16, "v/v_new/do/du");
    }
    TORCH_CHECK(GateType(g, q), "expected BF16 or FP32 g");
    Check(g, q, {s.b, s.hv, s.t}, g.scalar_type(), "g");
    Check(beta, q, g.sizes(), g.scalar_type(), "beta");
    Check(a, q, {s.b, s.hv, s.t, chunk}, at::kBFloat16, "a");
    Check(h, q, {s.b, s.chunks, s.hv, stateVFirst ? s.v : 128, stateVFirst ? 128 : s.v},
          at::kBFloat16, "h");
    Check(dh, q, h.sizes(), at::kBFloat16, "dh");
    if (norm) {
        TORCH_CHECK(qRstd && kRstd, "normalization requires q_rstd and k_rstd");
        Check(*qRstd, q, {s.b, s.hk, s.t}, at::kFloat, "q_rstd");
        Check(*kRstd, q, qRstd->sizes(), at::kFloat, "k_rstd");
    }
    if (sigmoid) {
        TORCH_CHECK(betaRaw, "sigmoid requires beta_raw");
        Check(*betaRaw, q, beta.sizes(), beta.scalar_type(), "beta_raw");
    }
    Gradients out{at::empty(q.sizes(), q.options()), at::empty(k.sizes(), k.options()),
                  at::empty(v.sizes(), v.options()), at::empty(g.sizes(), g.options()),
                  at::empty(g.sizes(), g.options())};
    if (!q.is_meta()) {
        FinalizeInputs in{q.contiguous(), k.contiguous(), v.contiguous(), vNew.contiguous(),
                          dO.contiguous(), du.contiguous(), g.contiguous(), beta.contiguous(),
                          h.contiguous(), dh.contiguous(), a.contiguous(),
                          norm ? qRstd->contiguous() : Tensor{}, norm ? kRstd->contiguous() : Tensor{},
                          sigmoid ? betaRaw->contiguous() : Tensor{}};
        Run("ChunkGatedDeltaRuleBwdFinalizeDirect", q, s,
            {Finalize(s, Platform{}, in, out, factor, norm, sigmoid, stateVFirst, useExp2)});
    }
    return {out.dq, out.dk, out.dv, out.dBeta, out.dG};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_gated_delta_rule_bwd_finalize(Tensor q, Tensor k, Tensor v, Tensor v_new, Tensor do, Tensor du, "
          "Tensor g, Tensor beta, Tensor h, Tensor dh, Tensor a, *, Tensor? q_rstd=None, Tensor? k_rstd=None, "
          "Tensor? beta_raw=None, int[]? cu_seqlens=None, int[]? chunk_indices=None, float? scale=None, "
          "int chunk_size=64, bool use_qk_l2_norm_in_kernel=False, bool use_beta_sigmoid_in_kernel=False, "
          "bool use_gate_in_kernel=False, bool state_v_first=False, bool use_exp2=True) "
          "-> (Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_gated_delta_rule_bwd_finalize", ChunkGatedDeltaRuleBwdFinalize);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_gated_delta_rule_bwd_finalize", ChunkGatedDeltaRuleBwdFinalize);
}
} // namespace ascend_ops::gdn
