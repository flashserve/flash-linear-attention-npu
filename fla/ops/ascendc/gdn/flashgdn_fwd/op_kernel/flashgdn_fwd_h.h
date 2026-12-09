// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. 复用实际 ChunkFwdH 的 A2 分派与计算核心。
#ifndef FLA_FLASHGDN_FWD_H_H
#define FLA_FLASHGDN_FWD_H_H

#include "flashgdn_fwd_tiling_data.h"
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_h/op_kernel/chunk_fwd_h_policy.h)
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_cube.h)
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_vec.h)

// 原 gated 工具头用 #ifndef 检查宏，但 O 已定义同名的 constexpr。
// 仅在此 include 内把其固定的两路 preload 常量展开为 2，避免重复定义。
#ifndef PING_PONG_STAGES
#define PING_PONG_STAGES 2
#define FLA_FLASHGDN_LOCAL_PING_PONG_STAGES
#endif
// actual H 自带同名的 MMAD primary，O 已引入 CATLASS 公共 primary。
// 仅改此本地副本的标识及其引用，使 H 保留自身策略实现，O 继续使用公共块。
#define BlockMmadTla FlashGdnHBlockMmadTla
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_h/op_kernel/arch22/chunk_fwd_h_utils.h)
#undef BlockMmadTla
#ifdef FLA_FLASHGDN_LOCAL_PING_PONG_STAGES
#undef PING_PONG_STAGES
#undef FLA_FLASHGDN_LOCAL_PING_PONG_STAGES
#endif

namespace FlashGdn {

// 与 chunk_fwd_h.cpp 的 RunFwdHTyped 在 arch22 上保持同一分派顺序。
// 仅编排模板，不复制 Prepare/H/O 中的计算、舍入或同步实现。
template <bool DenseT16>
__aicore__ inline void RunChunkFwdHCore(const GDN::FwdHKernelArgs &args)
{
    using Policy = GDN::FwdHCompilePolicy<GDN::FwdHGateMode::SCALAR_G, false, true, true, DenseT16>;
    if (GDN::RunFwdHGatedDispatch<float, Policy, false>(args)) {
        return;
    }
    if ASCEND_IS_AIC {
        const bool hasCubeWork = args.tiling.useInitialState || Policy::STORE_FINAL ||
            args.tiling.seqlen > static_cast<uint32_t>(GDN::FWD_H_CHUNK);
        if (!hasCubeWork) {
            return;
        }
        AscendC::TPipe pipe;
        GDN::ChunkFwdHCubeArch22<Policy, false> cube;
        cube.Init(args);
        cube.Process();
    }
    if ASCEND_IS_AIV {
        AscendC::TPipe pipe;
        GDN::ChunkFwdHVecArch22<float, Policy, false> vec;
        vec.Init(args);
        vec.Process();
    }
}

__aicore__ inline void StateFullDomain(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user,
                                     GM_ADDR k, GM_ADDR cu, GM_ADDR indices,
                                     GM_ADDR initialState, GM_ADDR finalState)
{
    const auto &h = t.hTiling;
    GDN::FwdHKernelArgs args{};
    // 始终是用户原始 K；Prepare 在混合 K/V 布局下的临时转换不改变此地址。
    args.k = k;
    args.w = user + t.wOffset;
    args.u = user + t.uOffset;
    args.g = user + t.gCumsumOffset;
    args.initialState = t.hasInitialState ? initialState : nullptr;
    args.cuSeqlens = t.isVarlen ? cu : nullptr;
    args.chunkIndices = t.isVarlen ? indices : nullptr;
    args.h = user + t.hOffset;
    args.vNew = user + t.vNewOffset;
    args.finalState = finalState;
    args.workspace = user + t.scratchOffset;
    args.tiling.batch = static_cast<uint32_t>(h.batch);
    args.tiling.seqlen = static_cast<uint32_t>(h.seqlen);
    args.tiling.kNumHead = static_cast<uint32_t>(h.kNumHead);
    args.tiling.vNumHead = static_cast<uint32_t>(h.vNumHead);
    args.tiling.kHeadDim = static_cast<uint32_t>(h.kHeadDim);
    args.tiling.vHeadDim = static_cast<uint32_t>(h.vHeadDim);
    args.tiling.chunkSize = static_cast<uint32_t>(h.chunkSize);
    args.tiling.useInitialState = h.useInitialState;
    args.tiling.storeFinalState = h.storeFinalState;
    args.tiling.isVariedLen = h.isVariedLen;
    // layout 只描述 K 的物理顺序。原生 gated 路径将其传给 preload 的 kStride/
    // cube2OffsetK；普通 Cube 使用 FwdHKOffset/kRowStride。W/U/g 仍为 head-major。
    args.tiling.layout = h.layout;
    args.tiling.shapeBatch = static_cast<uint32_t>(h.shapeBatch);
    args.tiling.tokenBatch = static_cast<uint32_t>(h.tokenBatch);
    args.tiling.vWorkspaceOffset = static_cast<uint64_t>(h.vWorkspaceOffset);
    args.tiling.vUpdateWorkspaceOffset = static_cast<uint64_t>(h.vUpdateWorkspaceOffset);
    args.tiling.kDecayWorkspaceOffset = static_cast<uint64_t>(h.kDecayWorkspaceOffset);
    args.tiling.hWorkspaceOffset = static_cast<uint64_t>(h.hWorkspaceOffset);
    args.tiling.coreBoundCount = static_cast<uint32_t>(h.coreBoundCount);
    if (args.tiling.coreBoundCount > GDN::FWD_H_MAX_CORE_BOUNDS) args.tiling.coreBoundCount = 0;
    args.tiling.coreBoundsGm = h.coreTaskBounds;
    args.tiling.gatedEngine = static_cast<uint32_t>(h.gatedEngine);
    // 与原 ChunkFwdH tiling 的 dense-T16 条件相同；gated 分支先于该通用模板生效。
    const uint64_t tasks = static_cast<uint64_t>(args.tiling.batch) * args.tiling.vNumHead;
    if (!args.tiling.isVariedLen && tasks <= 2ULL * AscendC::GetBlockNum()) {
        RunChunkFwdHCore<true>(args);
    } else {
        RunChunkFwdHCore<false>(args);
    }
}

} // namespace FlashGdn
#endif
