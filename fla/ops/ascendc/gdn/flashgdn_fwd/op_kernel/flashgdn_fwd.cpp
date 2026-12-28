// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. A2/A3 FlashGdnFwd 单次 MIX 发射，特性计算与 Stream32 共享生命周期。
#include "kernel_operator.h"
#include "flashgdn_fwd_tiling_data.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
// CANN 生成的 MIX 入口引用 matmul 命名空间，需直接包含 SDK 声明。
#include "lib/matmul_intf.h"
#include "flashgdn_pipe.h"
#include "flashgdn_features_state.h"
#include "flashgdn_features_input.h"
#include "flashgdn_features_solve.h"

namespace FlashGdn {

__aicore__ inline void FinishStage()
{
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<false>();
}

__aicore__ inline void StoreEmptyStates(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR cu,
                                      GM_ADDR initialState, GM_ADDR finalState)
{
    if ASCEND_IS_AIV {
        const uint64_t aiv = AscendC::GetBlockIdx();
        const uint64_t aivs = static_cast<uint64_t>(AscendC::GetBlockNum()) * AscendC::GetSubBlockNum();
        AscendC::GlobalTensor<int64_t> lengths;
        lengths.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cu));
        AscendC::GlobalTensor<float> source, destination;
        if (t.hasInitialState) source.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initialState));
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(finalState));
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> storage;
        constexpr uint32_t TILE = 1024;
        pipe.InitBuffer(storage, TILE * sizeof(float));
        auto state = storage.Get<float>();
        const uint64_t tasks = t.sequenceCount * t.valueHeads;
        for (uint64_t task = aiv; task < tasks; task += aivs) {
            const uint64_t sequence = task / t.valueHeads;
            if (lengths.GetValue(sequence) != lengths.GetValue(sequence + 1)) continue;
            for (uint32_t row = 0; row < kHeadDim * kHeadDim; row += TILE) {
                const uint64_t offset = task * kHeadDim * kHeadDim + row;
                if (t.hasInitialState) {
                    AscendC::DataCopy(state, source[offset], TILE);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                } else {
                    AscendC::Duplicate(state, 0.0f, TILE);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                }
                AscendC::DataCopy(destination[offset], state, TILE);
                if (t.hasInitialState) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }
            }
        }
    }
}

__aicore__ inline bool ValidContract(const __gm__ FlashGdnFwdTilingData &t)
{
    if (t.abiVersion != kAbiVersion || !t.batch || !t.tokens || !t.sequenceCount || !t.keyHeads ||
        !t.valueHeads || t.valueHeads % t.keyHeads || t.tokens > UINT32_MAX - 31 ||
        t.sequenceCount > UINT32_MAX / t.valueHeads || !t.streamChunks || !t.publicChunks ||
        t.publicChunks > t.streamChunks || t.streamChunks > t.tokens ||
        t.streamBytes > t.userWorkspaceBytes || t.tokenMajorMask > 31 || (t.features & ~Features::kAll) ||
        (t.chunkSize != 32 && t.chunkSize != 64 && t.chunkSize != 128)) return false;
    if (t.isVarlen ? t.batch != 1 : t.batch != t.sequenceCount || t.hasEmptySequences ||
        t.streamChunks != (t.tokens + kChunkSize - 1) / kChunkSize) return false;
    if (!t.scoreCores || !t.stateCores || t.cubeCores != AscendC::GetBlockNum()) return false;
    return t.cubeCores == 1 ? t.scoreCores == 1 && t.stateCores == 1 :
        t.scoreCores < t.cubeCores && t.stateCores == t.cubeCores - t.scoreCores;
}

__aicore__ inline void RunStream(const __gm__ FlashGdnFwdTilingData &t, Features::Buffers &x,
                                GM_ADDR v, GM_ADDR initialState, GM_ADDR output, GM_ADDR finalState, GM_ADDR user)
{
    using namespace Features;
    const uint64_t flags = t.features;
    const bool vk = flags & kVFirst;
    const bool bf16 = flags & kBf16State;
    const bool storeFinal = !(flags & kNoFinal);
    const uint64_t chains = t.sequenceCount * t.valueHeads;
    GM_ADDR seed = initialState;
    GM_ADDR ht = storeFinal ? finalState : nullptr;
    if (flags & kGate) x.gEff = user + t.gateOffset;
    if ((flags & kNorm) && !(flags & kKeep)) {
        x.qHat = user + t.normQOffset;
        x.kHat = user + t.normKOffset;
    }
    if (vk || bf16) {
        if (t.hasInitialState) seed = user + t.seedKvOffset;
        if (storeFinal) ht = user + t.finalKvOffset;
    }
    // 变换只在有消费者时发生。两个核型必须以完全相同的条件进入全局屏障。
    if ((flags & (kNorm | kGate | kSigmoid | kKeep)) || seed != initialState) {
#if defined(__DAV_C220_VEC__)
        AscendC::TPipe pipe;
        if (seed != initialState) {
            if (bf16) ConvertStates<true, false>(initialState, seed, chains, vk);
            else ConvertStates<false, false>(initialState, seed, chains, true);
        }
        if (flags & (kNorm | kGate | kSigmoid | kKeep)) PrepareInputs(t, x);
#endif
        FinishStage();
    }
    if (flags & kKeep) {
#if defined(__DAV_C220_VEC__)
        AscendC::TPipe pipe;
        ExportA(t, x);
#endif
        FinishStage();
    }
    if (storeFinal && t.hasEmptySequences) StoreEmptyStates(t, x.cu, seed, ht);
    {
        // CreateVecIndex 等基础 API 通过当前 TPipe 获取临时事件。
        AscendC::TPipe pipe;
        Stream32::Plan stream;
        stream.q = flags & kNorm ? x.qHat : x.q;
        stream.k = flags & kNorm ? x.kHat : x.k;
        stream.v = v;
        stream.g = flags & kGate ? x.gEff : x.g;
        stream.beta = flags & kSigmoid ? x.betaEff : x.beta;
        stream.o = output;
        stream.init = seed;
        stream.ht = ht;
        if (!stream.Setup(t, user, x.cu, x.indices, x.h)) return;
        stream.Run();
    }
    if ((storeFinal && (vk || bf16)) || (vk && (flags & kHistory))) {
        FinishStage();
#if defined(__DAV_C220_VEC__)
        AscendC::TPipe pipe;
        if (storeFinal) {
            if (bf16) ConvertStates<false, true>(ht, finalState, chains, vk);
            else ConvertStates<false, false>(ht, finalState, chains, true);
        }
        if (vk && (flags & kHistory)) {
            ConvertStates<true, true>(x.h, x.h, t.batch * t.publicChunks * t.valueHeads, true);
        }
#endif
    }
}

} // namespace FlashGdn

REGISTER_TILING_DEFAULT(FlashGdn::FlashGdnFwdTilingData);
extern "C" __global__ __aicore__ void flashgdn_fwd(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
    GM_ADDR cu_seqlens, GM_ADDR initial_state, GM_ADDR chunk_indices, GM_ADDR a_log, GM_ADDR dt_bias,
    GM_ADDR o, GM_ADDR final_state, GM_ADDR g_cumsum, GM_ADDR a, GM_ADDR beta_eff, GM_ADDR h,
    GM_ADDR q_hat, GM_ADDR k_hat, GM_ADDR q_rstd, GM_ADDR k_rstd,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const auto &t = *reinterpret_cast<const __gm__ FlashGdn::FlashGdnFwdTilingData *>(tiling);
    if (!FlashGdn::ValidContract(t) || (t.isVarlen && (!cu_seqlens || !chunk_indices)) ||
        (t.hasInitialState && !initial_state)) return;
    FlashGdn::Features::Buffers x{q, k, g, beta, cu_seqlens, chunk_indices, a_log, dt_bias,
                                 g_cumsum, a, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd, nullptr};
    FlashGdn::RunStream(t, x, v, initial_state, o, final_state, AscendC::GetUserWorkspace(workspace));
}
#endif
