// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. A2/A3 有限槽原生 Prepare -> H -> O 单入口。
#include "kernel_operator.h"
#include "flashgdn_fwd_tiling_data.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
// O 头提供公共的 PING_PONG_STAGES/AlignUp 等；H preload 无需重复包含 general H。
#include "../../chunk_gdn_fwd/chunk_fwd_o/op_kernel/gemm/kernel/gdn_fwd_o_kernel.hpp"
#include "../../chunk_gdn_fwd/chunk_gated_delta_rule_fwd_h/op_kernel/gemm/kernel/gdn_fwd_h_kernel_preload.hpp"
#include "lib/matmul_intf.h"
#include "../../chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/arch22/chunk_gated_delta_rule_fwd_prepare.h"
#include "flashgdn_fwd_pack.h"

namespace FlashGdn {

__aicore__ inline void FinishStage()
{
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<false>();
}

__aicore__ inline bool ValidContract(const __gm__ FlashGdnFwdTilingData &t)
{
    if (t.abiVersion != kAbiVersion || t.keyHeads == 0 || t.valueHeads == 0 ||
        t.valueHeads % t.keyHeads != 0 || t.slots == 0 || t.windowTokens == 0 ||
        t.windowTokens % kChunkSize != 0 || t.cubeCores != AscendC::GetBlockNum() ||
        t.slots > UINT32_MAX || t.windowTokens > UINT32_MAX ||
        (t.isVarlen == 0 && t.sequenceCount != t.batch) || t.stageLimit > 3) return false;
    const auto &h = t.hTiling;
    const auto &o = t.oTiling;
    // 所有参与核基于相同只读 tiling 得出同一结论；无核可单独越过阶段 barrier。
    return h.batch == 1 && h.shapeBatch == 1 && h.tokenBatch == 1 && h.isVariedLen == 0 &&
        h.seqlen == static_cast<int64_t>(t.windowTokens) &&
        h.kNumHead == static_cast<int64_t>(t.slots) && h.vNumHead == h.kNumHead &&
        h.kHeadDim == kHeadDim && h.vHeadDim == kHeadDim && h.chunkSize == kChunkSize &&
        h.useInitialState && h.storeFinalState && h.dataType == 1 && h.gDataType == 2 &&
        h.stateDataType == 2 && h.useG && !h.useGk &&
        o.shapeBatch == 1 && o.tokenBatch == 1 && o.isVariedLen == 0 &&
        o.seqlen == h.seqlen && o.kNumHead == h.kNumHead && o.vNumHead == h.vNumHead &&
        o.kHeadDim == kHeadDim && o.vHeadDim == kHeadDim && o.chunkSize == kChunkSize &&
        o.dataType == 1 && o.gDataType == 2 && o.stateVFirst == 0 &&
        o.outputLayout == GDN::CHUNK_FWD_O_LAYOUT_BNSD;
}

__aicore__ inline void PrepareWindow(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user)
{
    GdnUnifiedPrepare::Args args{};
    args.k = user + t.kOffset;
    args.v = user + t.vOffset;
    args.beta = user + t.betaOffset;
    args.rawG = user + t.rawGOffset;
    args.gBht = user + t.gCumsumOffset;
    args.a = user + t.aOffset;
    args.w = user + t.wOffset;
    args.u = user + t.uOffset;
    args.scratch = user + t.scratchOffset;
    args.batch = 1;
    args.hk = t.slots;
    args.hv = t.slots;
    args.tokens = t.windowTokens;
    args.nt = t.windowTokens / kChunkSize;
    // 复用当前 A2 Prepare 的完整 BF16 舍入路径，仅改变其有限工作域。
    GdnUnifiedPrepare::Run<bfloat16_t, false, 128, 64, 0, false>(args);
}

__aicore__ inline void StateWindow(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user,
                                  GM_ADDR stateIn, GM_ADDR stateOut, GM_ADDR tiling)
{
    using Kernel = Catlass::Gemm::Kernel::GDNFwdHKernelPreload<bfloat16_t, float, float, float>;
    Kernel kernel;
    kernel.Init(user + t.kOffset, user + t.wOffset, user + t.uOffset, user + t.gCumsumOffset,
                stateIn, nullptr, nullptr, user + t.hOffset, user + t.vNewOffset, stateOut,
                tiling + offsetof(FlashGdnFwdTilingData, hTiling), user + t.scratchOffset);
    // 原生 H 内部也有 SyncAll：没有 H 任务的物理核仍执行 Init/Process。
    kernel.Process();
}

__aicore__ inline void OutputWindow(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user)
{
    GDN::ChunkFwdOTilingData local{};
    static_assert(sizeof(local) % sizeof(uint32_t) == 0, "Copy native O tiling in complete words");
    const auto *source = reinterpret_cast<const __gm__ uint32_t *>(&t.oTiling);
    auto *destination = reinterpret_cast<uint32_t *>(&local);
    for (uint32_t i = 0; i < sizeof(local) / sizeof(uint32_t); ++i) destination[i] = source[i];
    using Kernel = Catlass::Gemm::Kernel::GDNFwdOKernel<bfloat16_t, float, float, false>;
    Kernel kernel;
    kernel.Init(user + t.qOffset, user + t.kOffset, user + t.vNewOffset, user + t.hOffset,
                user + t.gCumsumOffset, nullptr, nullptr, user + t.oOffset,
                &local, user + t.scratchOffset);
    kernel.Process();
}

__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
                          GM_ADDR cuSeqlens, GM_ADDR initialState, GM_ADDR output,
                          GM_ADDR finalState, GM_ADDR workspace, GM_ADDR tiling)
{
    const auto &t = *reinterpret_cast<const __gm__ FlashGdnFwdTilingData *>(tiling);
    if (!ValidContract(t)) return;
    GM_ADDR user = AscendC::GetUserWorkspace(workspace);
    const uint64_t chains = t.sequenceCount * t.valueHeads;
    for (uint64_t wave = 0; wave < chains; wave += t.slots) {
        InitializeStates(t, cuSeqlens, initialState, user + t.state0Offset, wave);
        FinishStage();
        const uint64_t length = WaveLength(t, cuSeqlens, wave);
        GM_ADDR stateIn = user + t.state0Offset;
        GM_ADDR stateOut = user + t.state1Offset;
        // 所有核使用相同 wave 长度。短序列及无效槽以中性填充参与完整窗口。
        // 组件验收遇到全空 wave 也收集一次，便于检查 padding 和初态。
        const uint64_t end = t.stageLimit != 0 && length == 0 ? t.windowTokens : length;
        for (uint64_t window = 0; window < end; window += t.windowTokens) {
            CollectWindow(t, q, k, v, g, beta, cuSeqlens, user, wave, window);
            FinishStage();
            if (t.stageLimit == 1) return;
            PrepareWindow(t, user);
            FinishStage();
            if (t.stageLimit == 2) return;
            StateWindow(t, user, stateIn, stateOut, tiling);
            FinishStage();
            if (t.stageLimit == 3) return;
            OutputWindow(t, user);
            FinishStage();
            ScatterOutput(t, cuSeqlens, user + t.oOffset, output, wave, window);
            // O 槽的全部读者释放后，下一窗口才覆盖 Q/K/V/W/U/H/Vnew/O 和 scratch。
            FinishStage();
            GM_ADDR previous = stateIn;
            stateIn = stateOut;
            stateOut = previous;
        }
        ScatterStates(t, cuSeqlens, stateIn, finalState, wave);
        FinishStage();
    }
}

} // namespace FlashGdn

REGISTER_TILING_DEFAULT(FlashGdn::FlashGdnFwdTilingData);
extern "C" __global__ __aicore__ void flashgdn_fwd(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR cu_seqlens, GM_ADDR initial_state, GM_ADDR o, GM_ADDR final_state,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FlashGdn::Run(q, k, v, g, beta, cu_seqlens, initial_state, o, final_state, workspace, tiling);
}
#endif
