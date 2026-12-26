/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/op_kernel/chunk_gdn_bwd_intra_tiling_key.h"
#include "../chunk_gated_delta_rule_bwd/chunk_gated_delta_rule_bwd_direct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/op_host/chunk_gdn_bwd_intra_schedule.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/op_kernel/chunk_gdn_bwd_intra.cpp"

namespace ascend_ops::gdn {
namespace {
using IntraTiling = GDN::ChunkGdnBwdIntraTilingData;

template<uint32_t Group, uint32_t Main, uint32_t G, uint32_t Beta>
__global__ __aicore__ void IntraKernel(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a,
    GM_ADDR dO, GM_ADDR cu, GM_ADDR indices, GM_ADDR w, GM_ADDR u, GM_ADDR dvLocal, GM_ADDR workspace,
    IntraTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GDN::DispatchKernel<Group, Main, G, Beta>(q, k, v, g, beta, a, dO, cu, indices, w, u, dvLocal,
                                             AscendC::GetUserWorkspace(workspace), &tiling);
}

template<uint32_t Ratio = 1, class F>
void DispatchGroup(int64_t ratio, bool arch22, F launch)
{
    if (ratio == Ratio) {
        launch(std::integral_constant<uint32_t, Ratio>{});
    } else if constexpr (Ratio < 4) {
        DispatchGroup<Ratio + 1>(ratio, arch22, launch);
    } else if (arch22) {
        launch(std::integral_constant<uint32_t, CHUNK_GDN_BWD_INTRA_G_RUNTIME>{});
    } else {
        launch(std::integral_constant<uint32_t, G_KEY_GT4>{});
    }
}
} // namespace

Stage Intra(const Shape &s, const Platform &p, const Tensor &q, const Tensor &k, const Tensor &v,
            const Tensor &g, const Tensor &beta, const Tensor &a, const Tensor &dO,
            const Tensor &w, const Tensor &u, const Tensor &dvLocal, float scale, bool useExp2)
{
    const int64_t ratio = s.hv / s.hk;
    TORCH_CHECK(ratio <= optiling::IntraMaxGvaRatio(p.arch22), "HV/HK must be in [1, 16]");
    TORCH_CHECK(p.arch22 || ratio <= 4 || q.scalar_type() == at::kBFloat16, "A5 requires BF16 for HV/HK > 4");
    if (!p.arch22 && ratio > 4 && !s.counts.empty()) {
        int64_t expected = 0;
        for (const auto count : s.counts) {
            expected += count;
        }
        TORCH_CHECK(s.chunks == expected, "A5 requires complete chunk_indices for HV/HK > 4");
    }
    optiling::IntraSchedule schedule;
    TORCH_CHECK(optiling::BuildIntraSchedule(s.b * s.chunks, s.hv, s.hk, std::min(p.cores, p.vectorCores),
                                            p.arch22, false, p.systemBytes, schedule), "invalid Intra schedule");
    IntraTiling t{};
    t.batch = s.b;
    t.qkHeads = s.hk;
    t.valueHeads = s.hv;
    t.seqlen = s.t;
    t.keyDim = t.valueDim = 128;
    t.chunkSize = s.chunk;
    t.chunksPerBatch = (s.t + s.chunk - 1) / s.chunk;
    t.chunkCount = s.b * s.chunks;
    t.cg = schedule.cg;
    t.hvSliceCount = schedule.hvSlices;
    t.workCount = schedule.workCount;
    t.blockDim = schedule.blockDim;
    t.layout = s.tokenMajor ? GDN::IntraLayout::BSND : GDN::IntraLayout::BNSD;
    t.isVarlen = !s.counts.empty();
    t.useExp2 = useExp2;
    t.scale = scale;
    t.reserved = p.arch22 ? 2201 : 0;
    t.groupSize = ratio;
    const bool halfInput = q.scalar_type() == at::kHalf;
    const bool floatGate = g.scalar_type() == at::kFloat;
    const bool floatBeta = beta.scalar_type() == at::kFloat;
    const bool arch22 = p.arch22;
    return {schedule.workspaceBytes,
            [ratio, arch22, halfInput, floatGate, floatBeta, blockDim = schedule.blockDim, t,
             q, k, v, g, beta, a, dO, w, u, dvLocal](const Buffers &buf) {
                DispatchGroup(ratio, arch22, [&](auto group) {
                    Dispatch(halfInput, [&](auto fp16) {
                        Dispatch(floatGate, [&](auto gFp32) {
                            Dispatch(floatBeta, [&](auto betaFp32) {
                                IntraKernel<group, fp16, gFp32, betaFp32><<<blockDim, nullptr, buf.stream>>>(
                                    Ptr(q), Ptr(k), Ptr(v), Ptr(g), Ptr(beta), Ptr(a), Ptr(dO),
                                    buf.cu, buf.indices, Ptr(w), Ptr(u), Ptr(dvLocal), buf.workspace, t);
                            });
                        });
                    });
                });
            }};
}

namespace {
std::tuple<Tensor, Tensor, Tensor> ChunkGdnBwdIntra(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
    const Tensor &a, const Tensor &dO, double scale, int64_t chunk, Ints cu, Ints indices, bool useExp2)
{
    const c10::OptionalDeviceGuard guard(q.device());
    Shape s(q, v, chunk, cu, indices, false, Chunks::SUBSET);
    const auto dtype = q.scalar_type();
    TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf, "q must be BF16 or FP16");
    TORCH_CHECK(s.v == 128 && chunk == 64 && s.hv <= 16 * s.hk, "expected V=128, chunk_size=64 and HV/HK <= 16");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "scale must be finite");
    Check(k, q, q.sizes(), dtype, "k");
    Check(v, q, {s.b, s.hv, s.t, 128}, dtype, "v");
    Check(dO, q, v.sizes(), dtype, "d_o");
    Check(a, q, {s.b, s.hv, s.t, chunk}, dtype, "A");
    for (const auto &x : {g, beta}) {
        TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat, "g/beta must be BF16 or FP32");
        Check(x, q, v.sizes().slice(0, 3), x.scalar_type(), "g/beta");
    }
    auto w = at::empty(v.sizes(), q.options());
    auto u = at::empty_like(w);
    auto dvLocal = at::empty_like(w);
    if (!q.is_meta()) {
        Run("ChunkGdnBwdIntraDirect", q, s,
            {Intra(s, Platform{}, q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(),
                   a.contiguous(), dO.contiguous(), w, u, dvLocal, static_cast<float>(scale), useExp2)});
    }
    return {w, u, dvLocal};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_gdn_bwd_intra(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor A, Tensor d_o, "
          "float scale, int chunk_size, *, int[]? cu_seqlens=None, int[]? chunk_indices=None, "
          "bool use_exp2=True) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_gdn_bwd_intra", ChunkGdnBwdIntra);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_gdn_bwd_intra", ChunkGdnBwdIntra);
}
} // namespace ascend_ops::gdn
