/*
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "../chunk_gated_delta_rule_bwd/chunk_gated_delta_rule_bwd_direct.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling_processor.h"
#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp"

namespace ascend_ops::gdn {
namespace {
using HArgs = GDN::FwdHKernelArgs;

template<bool GateFp32, bool KeyGate, bool Exp2, bool StateFp32, bool VFirst, bool Store, bool Dense>
__global__ __aicore__ void FwdHKernel(HArgs input)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // Private copy: each core converts the original system workspace only once.
    HArgs args = input;
    AscendC::SetSysWorkspaceForce(input.workspace);
    args.workspace = AscendC::GetUserWorkspace(input.workspace);
    using Traits = GDN::FwdHKernelTraits<GateFp32 ? CHUNK_FWD_H_TPL_FP32 : CHUNK_FWD_H_TPL_BF16,
                                        128, KeyGate, Exp2, StateFp32, VFirst, Store, Dense>;
    GDN::RunFwdHTyped<typename Traits::GateT, typename Traits::CompilePolicy, VFirst>(args);
}

template<bool... Flags>
void LaunchH(HArgs args, uint32_t blocks, aclrtStream stream, const bool *flags)
{
    if constexpr (sizeof...(Flags) == 7) {
        FwdHKernel<Flags...><<<blocks, nullptr, stream>>>(args);
    } else if (*flags) {
        LaunchH<Flags..., true>(args, blocks, stream, flags + 1);
    } else {
        LaunchH<Flags..., false>(args, blocks, stream, flags + 1);
    }
}
} // namespace

Stage FwdH(Shape &s, const Platform &p, const Tensor &k, const Tensor &w, const Tensor &u,
           const Tensor &gate, const Tensor &initial, const Tensor &h, const Tensor &vNew,
           const Tensor &final, bool useExp2, bool stateVFirst)
{
    const bool keyGate = gate.dim() == 4;
    optiling::ChunkFwdHTilingContext ctx{};
    ctx.seqlen = s.t;
    ctx.kNumHead = s.hk;
    ctx.vNumHead = s.hv;
    ctx.kHeadDim = ctx.vHeadDim = 128;
    ctx.shapeBatchDim = s.b;
    ctx.hasCuSeqlens = !s.counts.empty();
    ctx.cuSeqlensDim0 = ctx.hasCuSeqlens ? s.sequences + 1 : 0;
    ctx.useInitialState = initial.defined();
    ctx.storeFinalState = final.defined();
    ctx.layout = s.tokenMajor ? GDN::FwdHLayout::BSND : GDN::FwdHLayout::BNSD;
    ctx.chunkSize = s.chunk;
    ctx.aicCoreNum = p.cores;
    ctx.libApiWorkSpaceSize = p.systemBytes;
    ctx.gatedEligible = p.arch22 && !keyGate;
    ctx.spreadChainsAllowed = p.arch22;
    if (p.arch22 && ctx.hasCuSeqlens) {
        ctx.seqChunkCounts = s.counts.data();
        ctx.seqCount = s.sequences;
    }
    ChunkFwdHPlainTilingData ht{};
    uint32_t blocks = 0;
    size_t bytes = 0;
    optiling::ChunkFwdHTilingProcessor(ctx).Process(ht, blocks, bytes);
    s.metadata.insert(s.metadata.end(), ht.coreTaskBounds, ht.coreTaskBounds + ht.coreBoundCount);
    HArgs args{};
    auto &t = args.tiling;
    t.batch = ht.batch;
    t.seqlen = ht.seqlen;
    t.kNumHead = ht.kNumHead;
    t.vNumHead = ht.vNumHead;
    t.kHeadDim = ht.kHeadDim;
    t.vHeadDim = ht.vHeadDim;
    t.chunkSize = ht.chunkSize;
    t.useInitialState = ht.useInitialState;
    t.storeFinalState = ht.storeFinalState;
    t.isVariedLen = ht.isVariedLen;
    t.layout = ht.layout;
    t.shapeBatch = ht.shapeBatch;
    t.tokenBatch = ht.tokenBatch;
    t.vWorkspaceOffset = ht.vWorkspaceOffset;
    t.vUpdateWorkspaceOffset = ht.vUpdateWorkspaceOffset;
    t.kDecayWorkspaceOffset = ht.kDecayWorkspaceOffset;
    t.hWorkspaceOffset = ht.hWorkspaceOffset;
    t.coreBoundCount = ht.coreBoundCount;
    t.gatedEngine = ht.gatedEngine;

    TORCH_CHECK(!initial.defined() || !final.defined() || initial.scalar_type() == final.scalar_type(),
                "chunk_fwd_h: initial_state and final_state dtypes must match");
    const bool fp32 = initial.defined() ? initial.scalar_type() == at::kFloat :
                      !final.defined() || final.scalar_type() == at::kFloat;
    const bool dense = p.arch22 && !ht.isVariedLen && ht.batch * ht.vNumHead <= 2 * blocks;
    const bool flags[] = {gate.scalar_type() == at::kFloat, keyGate, useExp2, fp32,
                          stateVFirst, final.defined(), dense};
    args.k = Ptr(k);
    args.w = Ptr(w);
    args.u = Ptr(u);
    args.g = keyGate ? nullptr : Ptr(gate);
    args.gk = keyGate ? Ptr(gate) : nullptr;
    args.initialState = Ptr(initial);
    args.h = Ptr(h);
    args.vNew = Ptr(vNew);
    args.finalState = Ptr(final);
    return {bytes, [args, blocks, flags, k, w, u, gate, initial, h, vNew, final](const Buffers &buf) mutable {
        (void)k;
        (void)w;
        (void)u;
        (void)gate;
        (void)initial;
        (void)h;
        (void)vNew;
        (void)final;
        args.cuSeqlens = buf.cu;
        args.chunkIndices = buf.indices;
        args.workspace = buf.workspace;
        args.tiling.coreBoundsGm = buf.bounds;
        LaunchH(args, blocks, buf.stream, flags);
    }};
}

namespace {
std::tuple<Tensor, Tensor, OptionalTensor> ChunkFwdH(
    const Tensor &k, const Tensor &w, const Tensor &u, const OptionalTensor &g, const OptionalTensor &gk,
    const OptionalTensor &initial, bool storeFinal, int64_t chunk, bool saveNew, Ints cu, Ints indices,
    bool useExp2, bool stateVFirst)
{
    const c10::OptionalDeviceGuard guard(k.device());
    Shape s(k, u, chunk, cu, indices);
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && s.v == 128 && chunk == 64 && saveNew,
                "chunk_fwd_h requires BF16, K=V=128, chunk_size=64 and save_new_value=True");
    Check(w, k, {s.b, s.hv, s.t, 128}, k.scalar_type(), "w");
    Check(u, k, w.sizes(), k.scalar_type(), "u");
    TORCH_CHECK(g.has_value() != gk.has_value(), "supply exactly one of g and gk");
    const auto &gate = g ? *g : *gk;
    TORCH_CHECK(GateType(gate, k) && (!gk || s.hk == s.hv), "invalid gate type or gk head count");
    Check(gate, k, g ? w.sizes().slice(0, 3) : w.sizes(), gate.scalar_type(), "gate");
    if (initial) {
        TORCH_CHECK(GateType(*initial, k), "initial_state requires BF16 or FP32");
        Check(*initial, k, {s.sequences, s.hv, 128, 128}, initial->scalar_type(), "initial_state");
    }
    auto h = at::empty({s.b, s.chunks, s.hv, 128, 128}, k.options());
    auto vNew = at::empty(w.sizes(), k.options());
    Tensor final;
    if (storeFinal) {
        final = at::empty({s.sequences, s.hv, 128, 128},
                          initial ? initial->options() : k.options().dtype(at::kFloat));
    }
    if (!k.is_meta()) {
        Run("ChunkFwdHDirect", k, s, {FwdH(s, Platform{}, k.contiguous(), w.contiguous(), u.contiguous(),
            gate.contiguous(), initial ? initial->contiguous() : Tensor{}, h, vNew, final, useExp2, stateVFirst)});
    }
    return {h, vNew, storeFinal ? OptionalTensor(final) : c10::nullopt};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("chunk_fwd_h(Tensor k, Tensor w, Tensor u, *, Tensor? g=None, Tensor? gk=None, "
          "Tensor? initial_state=None, bool output_final_state=False, int chunk_size=64, "
          "bool save_new_value=True, int[]? cu_seqlens=None, int[]? chunk_indices=None, "
          "bool use_exp2=False, bool state_v_first=False) -> (Tensor, Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("chunk_fwd_h", ChunkFwdH);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("chunk_fwd_h", ChunkFwdH);
}
} // namespace ascend_ops::gdn
