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
        constexpr uint32_t TILE = 1024;
        auto state = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, 0, TILE);
        // 可选的 A 导出以 MTE3→V 交出 UB 低地址；读初态的 MTE2 也要等它释放。
        if (t.hasInitialState) Features::Fence<AscendC::HardEvent::V_MTE2>();
        const uint64_t tasks = t.sequenceCount * t.valueHeads;
        for (uint64_t task = aiv; task < tasks; task += aivs) {
            const uint64_t sequence = task / t.valueHeads;
            if (lengths.GetValue(sequence) != lengths.GetValue(sequence + 1)) continue;
            for (uint32_t row = 0; row < kHeadDim * kHeadDim; row += TILE) {
                const uint64_t offset = task * kHeadDim * kHeadDim + row;
                if (t.hasInitialState) {
                    AscendC::DataCopy(state, source[offset], TILE);
                    Features::Fence<AscendC::HardEvent::MTE2_MTE3>();
                } else {
                    AscendC::Duplicate(state, 0.0f, TILE);
                    Features::Fence<AscendC::HardEvent::V_MTE3>();
                }
                AscendC::DataCopy(destination[offset], state, TILE);
                if (t.hasInitialState) {
                    Features::Fence<AscendC::HardEvent::MTE3_MTE2>();
                } else {
                    Features::Fence<AscendC::HardEvent::MTE3_V>();
                }
            }
        }
        // Stream32::Initialize 的首条向量指令会覆盖同一段 UB。
        if (t.hasInitialState) Features::Fence<AscendC::HardEvent::MTE3_V>();
    }
}

__aicore__ inline bool ValidContract(const __gm__ FlashGdnFwdTilingData &t)
{
    if (t.abiVersion != kAbiVersion || !t.batch || !t.tokens || !t.sequenceCount || !t.keyHeads ||
        !t.valueHeads || t.valueHeads % t.keyHeads || t.tokens > UINT32_MAX - 31 ||
        t.sequenceCount > UINT32_MAX / t.valueHeads || !t.chunks || t.chunks > t.tokens ||
        !t.windowChunks || t.windowChunks > t.batch * t.chunks ||
        (!t.isVarlen && t.windowChunks > t.chunks && t.windowChunks % t.chunks != 0) ||
        t.streamBytes > t.userWorkspaceBytes || t.tokenMajorMask > 31 || (t.features & ~Features::kAll)) return false;
    if (t.isVarlen ? t.batch != 1 : t.batch != t.sequenceCount || t.hasEmptySequences ||
        t.chunks != (t.tokens + kChunkSize - 1) / kChunkSize) return false;
    if (!t.scoreCores || !t.stateCores || t.cubeCores != AscendC::GetBlockNum()) return false;
    return t.cubeCores == 1 ? t.scoreCores == 1 && t.stateCores == 1 :
        t.scoreCores < t.cubeCores && t.stateCores == t.cubeCores - t.scoreCores;
}

__aicore__ inline void RunStream(const __gm__ FlashGdnFwdTilingData &t, Features::Buffers &x,
                                GM_ADDR v, GM_ADDR initialState, GM_ADDR output, GM_ADDR finalState, GM_ADDR user)
{
    using namespace Features;
    // 各阶段均使用显式 UB 视图及配对事件，共用一个 TPipe，避免阶段析构时重复排空。
    AscendC::TPipe pipe;
    const uint64_t flags = t.features;
    const bool vk = flags & kVFirst;
    const bool bf16 = flags & kBf16State;
    const bool storeFinal = !(flags & kNoFinal);
    const uint64_t chains = t.sequenceCount * t.valueHeads;
    GM_ADDR seed = initialState;
    GM_ADDR ht = storeFinal ? finalState : nullptr;
    const bool keep = flags & kKeep;
    if ((flags & kGate) && !keep) x.gEff = user + t.gateOffset;
    if ((flags & kNorm) && !keep) {
        x.qHat = user + t.normQOffset;
        x.kHat = user + t.normKOffset;
    }
    if (vk || bf16) {
        if (t.hasInitialState) seed = user + t.seedKvOffset;
        if (storeFinal) ht = user + t.finalKvOffset;
    }
    // 公开结果覆盖全序列，只生成一次。不导出时，按窗生成私有 Q/K 和门控增量。
    if (keep || seed != initialState) {
#if defined(__DAV_C220_VEC__)
        if (seed != initialState) {
            if (bf16) ConvertStates<true, false>(initialState, seed, chains, vk);
            else ConvertStates<false, false>(initialState, seed, chains, true);
        }
        if (keep) PrepareInputs(t, x, t.batch, t.tokens);
#endif
        AscendC::SyncAll<false>();
    }
#if defined(__DAV_C220_VEC__)
    // A 只导出给调用方，递推不读它。ProcessTile 已用 MTE3→V 交出本核 UB，
    // 全核会合延至 Stream32 初始化完成，不能推迟输入变换后的同步。
    if (keep) ExportA(t, x);
#endif
    if (storeFinal && t.hasEmptySequences) StoreEmptyStates(t, x.cu, seed, ht);
    const uint64_t total = t.batch * t.chunks;
    for (uint64_t pos = 0; pos < total; ) {
        // 上一窗所有 KK/QK 读者、队列和跨窗 H 写回均已结束，才可重置同一组槽。
        if (pos) AscendC::SyncAll<false>();
        Window w;
        pos += w.Select(t, x, pos);
        const uint64_t row = (t.isVarlen ? 0 : w.first * t.tokens) + w.start;
        const uint64_t stateOffset = w.first * t.valueHeads * 65536;
        Buffers local = x;
        local.q = w.Slice(x.q, t, t.keyHeads, 1, 256);
        local.k = w.Slice(x.k, t, t.keyHeads, 2, 256);
        local.g = w.Slice(x.g, t, t.valueHeads, 8, 4);
        local.beta = w.Slice(x.beta, t, t.valueHeads, 16, 4);
        if (flags & kSigmoid) local.betaEff += row * t.valueHeads * 4;
        if (keep && (flags & kNorm)) {
            local.qHat += row * t.keyHeads * 256;
            local.kHat += row * t.keyHeads * 256;
        }
        if (!keep && (flags & (kNorm | kGate | kSigmoid))) {
#if defined(__DAV_C220_VEC__)
            PrepareInputs(t, local, w.batches, w.rows);
#endif
            AscendC::SyncAll<false>();
        }
        Stream32::Plan stream;
        stream.q = flags & kNorm ? local.qHat : local.q;
        stream.k = flags & kNorm ? local.kHat : local.k;
        stream.v = w.Slice(v, t, t.valueHeads, 4, 256);
        stream.g = keep ? x.gCumsum + row * t.valueHeads * 4 : (flags & kGate ? x.gEff : local.g);
        stream.beta = flags & kSigmoid ? local.betaEff : local.beta;
        stream.o = output + row * t.valueHeads * 256;
        stream.init = seed ? seed + stateOffset : nullptr;
        stream.ht = ht ? ht + stateOffset : nullptr;
        if (!stream.Setup(t, user, x.cu, x.indices, x.h, w)) return;
        stream.Run();
    }
    if ((storeFinal && (vk || bf16)) || (vk && (flags & kHistory))) {
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if (storeFinal) {
            if (bf16) ConvertStates<false, true>(ht, finalState, chains, vk);
            else ConvertStates<false, false>(ht, finalState, chains, true);
        }
        if (vk && (flags & kHistory)) {
            ConvertStates<true, true>(x.h, x.h, t.batch * t.chunks * t.valueHeads, true);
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
