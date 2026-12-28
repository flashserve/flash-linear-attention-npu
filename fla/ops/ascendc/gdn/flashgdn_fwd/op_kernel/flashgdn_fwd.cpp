// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. A2/A3 FlashGdnFwd 单次 MIX 发射，特性计算与 Stream32 共享生命周期。
#include "kernel_operator.h"
#include "flashgdn_fwd_tiling_data.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#include "flashgdn_fwd_full_layout.h"
#include FLA_FLASHGDN_DEPENDENCY(chunk_fwd_o/op_kernel/gemm/kernel/gdn_fwd_o_kernel.hpp)
#include "flashgdn_fwd_physical_o.h"
#include "flashgdn_fwd_h.h"
#include "lib/matmul_intf.h"
#include FLA_FLASHGDN_DEPENDENCY(chunk_gated_delta_rule_fwd_prepare/op_kernel/arch22/chunk_gated_delta_rule_fwd_prepare.h)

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

__aicore__ inline bool ValidContract(const __gm__ FlashGdnFwdTilingData &t)
{
    if (t.abiVersion != kAbiVersion || t.batch == 0 || t.tokens == 0 ||
        t.sequenceCount == 0 || t.keyHeads == 0 || t.valueHeads == 0 ||
        t.batch > UINT32_MAX || t.tokens > UINT32_MAX || t.sequenceCount > UINT32_MAX ||
        t.keyHeads > UINT32_MAX || t.valueHeads > UINT32_MAX ||
        t.valueHeads % t.keyHeads != 0 || t.isVarlen > 1 || t.hasInitialState > 1 ||
        t.hasEmptySequences > 1 || t.cubeCores != AscendC::GetBlockNum() ||
        (t.isVarlen ? t.batch != 1 : t.sequenceCount != t.batch || t.hasEmptySequences != 0) ||
        t.stageLimit > 2 || t.streamBytes > t.userWorkspaceBytes ||
        (t.features & ~Features::kAll) || !t.publicChunks ||
        (t.chunkSize != 32 && t.chunkSize != 64 && t.chunkSize != 128)) return false;
    // 仅旧路径消费全域 scratch。Stream32 在得出实际槽数后单独校验。
    if ((t.stageLimit != 0 || t.cubeCores <= 1) &&
        (t.scratchOffset > t.userWorkspaceBytes ||
         t.scratchBytes > t.userWorkspaceBytes - t.scratchOffset)) return false;
    if (!FullLayoutContractValid(t)) return false;
    const auto &p = t.prepareTiling;
    const auto &h = t.hTiling;
    const auto &o = t.oTiling;
    if (h.vUpdateWorkspaceOffset < 0 || h.kDecayWorkspaceOffset < h.vUpdateWorkspaceOffset ||
        static_cast<uint64_t>(h.kDecayWorkspaceOffset - h.vUpdateWorkspaceOffset) <
            t.cubeCores * 2 * kChunkSize * kHeadDim * sizeof(uint16_t) * 2) return false;
    if (p.batch != t.batch || p.hk != t.keyHeads || p.hv != t.valueHeads || p.tokens != t.tokens ||
        p.bt != kChunkSize || p.valueDim != kHeadDim || p.nt == 0 || p.nt > UINT32_MAX ||
        p.isVarlen != t.isVarlen || p.cores != t.cubeCores || p.userWorkspaceBytes > t.scratchBytes ||
        p.outputA != 0 || p.internalAOffset != 0 || p.internalABytes != 0 ||
        p.userWorkspaceBytes != p.scratchBytes || t.aOffset != 0 ||
        p.useQkNorm || p.useGate || p.useDtBias || p.useBetaSigmoid || p.allowNegEigval || p.useExp2 ||
        (!t.isVarlen && p.nt != (t.tokens / kChunkSize + (t.tokens % kChunkSize != 0)))) return false;
    // 紧凑 QH 与 BF16 递推槽共用本区，先校验除数和乘法上界，再计算地址。
    if (t.hOffset % 512 || t.hOffset > t.scratchOffset ||
        t.vNewOffset != t.wOffset || t.wOffset > t.uOffset || t.uOffset > t.hOffset ||
        t.batch > (t.uOffset - t.wOffset) / sizeof(uint16_t) / kHeadDim / t.valueHeads / t.tokens ||
        t.batch > (t.scratchOffset - t.hOffset) / sizeof(float) / kHeadDim / t.valueHeads / t.tokens) return false;
    const uint64_t qhBytes = t.batch * t.valueHeads * t.tokens * kHeadDim * sizeof(float);
    if (t.sequenceCount > (t.scratchOffset - t.hOffset - qhBytes) /
        sizeof(uint16_t) / kHeadDim / kHeadDim / t.valueHeads) return false;
    // 原生 H/O 的 task 计数为 uint32；逐项限界，避免乘积在检查前回绕。
    if (t.sequenceCount > UINT32_MAX / t.valueHeads ||
        t.batch > UINT32_MAX / p.nt || t.batch * p.nt > UINT32_MAX / t.valueHeads) return false;
    const uint64_t sequences = t.isVarlen ? t.sequenceCount : t.batch;
    const uint64_t tokenBatch = t.isVarlen ? t.sequenceCount : 1;
    // 所有物理核均从同一只读 tiling 决定；随后原生阶段按真实任务数自然闲置。
    return h.batch == static_cast<int64_t>(sequences) && h.shapeBatch == static_cast<int64_t>(t.batch) &&
        h.tokenBatch == static_cast<int64_t>(tokenBatch) && h.isVariedLen == static_cast<int64_t>(t.isVarlen) &&
        h.seqlen == static_cast<int64_t>(t.tokens) &&
        h.kNumHead == static_cast<int64_t>(t.keyHeads) && h.vNumHead == static_cast<int64_t>(t.valueHeads) &&
        h.kHeadDim == kHeadDim && h.vHeadDim == kHeadDim && h.chunkSize == kChunkSize &&
        h.useInitialState == static_cast<bool>(t.hasInitialState) && h.storeFinalState &&
        h.layout == ((t.tokenMajorMask & 2) ? GDN::FwdHLayout::BSND : GDN::FwdHLayout::BNSD) &&
        h.gatedEngine == 1 &&
        o.shapeBatch == h.shapeBatch && o.tokenBatch == h.tokenBatch && o.isVariedLen == h.isVariedLen &&
        o.seqlen == h.seqlen && o.kNumHead == h.kNumHead && o.vNumHead == h.vNumHead &&
        o.kHeadDim == kHeadDim && o.vHeadDim == kHeadDim && o.chunkSize == kChunkSize &&
        o.dataType == 1 && o.gDataType == 2 && o.stateVFirst == 0 &&
        o.outputLayout == GDN::CHUNK_FWD_O_LAYOUT_BSND;
}

__aicore__ inline void PrepareFullDomain(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user,
                                       GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta,
                                       GM_ADDR cu, GM_ADDR indices,
                                       uint32_t tailChunks = 0, uint32_t firstCore = 0)
{
    const auto &p = t.prepareTiling;
    GdnUnifiedPrepare::Args args{};
    args.k = k;
    args.q = q;
    // PairKkQk 两个分数面共用每核区，不使用外部 raw QK。
    args.qkRaw = nullptr;
    args.qkMasked = user + t.qkRawOffset;
    args.qTokenMajor = t.tokenMajorMask & 1;
    args.v = v;
    args.beta = beta;
    // 只有已在 Prefix 整理过 token-major beta 的路径额外写回。
    // 其余布局的 beta 已连续，直接沿用输入或原有转换结果。
    if ((t.tokenMajorMask & 30) == 30 || t.tokenMajorMask == 24) {
        args.betaEff = user + t.betaOffset;
    }
    args.rawG = g;
    args.cuSeqlens = t.isVarlen ? cu : nullptr;
    args.chunkIndices = t.isVarlen ? indices : nullptr;
    args.gBht = user + t.gCumsumOffset;
    args.a = nullptr; // 私有VectorSolve32不分配或访问全域A。
    args.w = user + t.wOffset;
    args.u = user + t.uOffset;
    args.scratch = user + t.scratchOffset;
    args.batch = p.batch;
    args.hk = p.hk;
    args.hv = p.hv;
    args.tokens = p.tokens;
    args.nt = p.nt;
    args.isVarlen = p.isVarlen;
    // 与独立 Prepare 相同：有效 FP32 beta、自然对数增量 g、无额外激活或归一化。
    constexpr bool vectorSolve32 = true;
    if (t.tokenMajorMask == 24) {
        GdnUnifiedPrepare::Run<bfloat16_t, false, 128, kChunkSize, 0, false, true, true, vectorSolve32, true>(args, tailChunks, firstCore);
    } else if ((t.tokenMajorMask & 30) == 30) {
        GdnUnifiedPrepare::Run<bfloat16_t, false, 128, kChunkSize, 1, false, true, true, vectorSolve32, true>(args, tailChunks, firstCore);
    } else if ((t.tokenMajorMask & 6) == 6) {
        GdnUnifiedPrepare::Run<bfloat16_t, false, 128, kChunkSize, 1, false, false, true, vectorSolve32, true>(args, tailChunks, firstCore);
    } else {
        GdnUnifiedPrepare::Run<bfloat16_t, false, 128, kChunkSize, 0, false, false, true, vectorSolve32, true>(args, tailChunks, firstCore);
    }
}

__aicore__ inline void OutputFullDomain(const __gm__ FlashGdnFwdTilingData &t, GM_ADDR user,
                                      GM_ADDR q, GM_ADDR k, GM_ADDR cu, GM_ADDR indices,
                                      GM_ADDR output, uint32_t firstChunk = 0, uint32_t chunkCount = 0,
                                      uint32_t firstCore = 0, GM_ADDR scratchOverride = nullptr)
{
    GDN::ChunkFwdOTilingData local{};
    static_assert(sizeof(local) % sizeof(uint32_t) == 0, "Copy native O tiling in complete words");
    const auto *source = reinterpret_cast<const __gm__ uint32_t *>(&t.oTiling);
    auto *destination = reinterpret_cast<uint32_t *>(&local);
    for (uint32_t i = 0; i < sizeof(local) / sizeof(uint32_t); ++i) destination[i] = source[i];
    const uint64_t qkLayout = t.tokenMajorMask & 3;
    if (qkLayout == 3) {
        RunPhysicalO<true, true>(t, user, q, k, cu, indices, output, local, firstChunk, chunkCount, firstCore, scratchOverride);
        return;
    }
    if (qkLayout == 1) {
        RunPhysicalO<true, false>(t, user, q, k, cu, indices, output, local, firstChunk, chunkCount, firstCore, scratchOverride);
        return;
    }
    if (qkLayout == 2) {
        RunPhysicalO<false, true>(t, user, q, k, cu, indices, output, local, firstChunk, chunkCount, firstCore, scratchOverride);
        return;
    }
    RunPhysicalO<false, false>(t, user, q, k, cu, indices, output, local, firstChunk, chunkCount, firstCore, scratchOverride);
}

// 原生 H 只调度非空序列。保持空序列的 FP32 末态，普通输入由 host 标志直接跳过。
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

// 仅对全体链等长且一轮可容纳的域。每个物理组在同一轮发布相同前缀。
// 预留 KDecay 为空，原 H 使用 VWork、VUpdate 的 hi/lo 和 HWork。
// 将 O 整段实际工作区的第一个槽平移到该空段，保留全物理核步长。
struct OutputPrefix {
    uint32_t firstCore{0};
    uint32_t latePrepare{0};
    uint32_t count{0};
    uint32_t total{0};
    uint64_t shift{0};
};

__aicore__ inline OutputPrefix PlanOutputPrefix(const __gm__ FlashGdnFwdTilingData &t)
{
    OutputPrefix p{};
    if (t.isVarlen || t.stageLimit != 0) return p;
    const uint64_t chains = t.batch * t.valueHeads;
    const uint64_t cores = t.cubeCores;
    const uint64_t active = chains <= cores ? chains : (chains + 1) / 2;
    if (active >= cores) return p;
    const uint64_t idle = cores - active;
    const uint64_t chunks = (t.tokens + kChunkSize - 1) / kChunkSize;
    // 让少量空闲组处理的前缀块数与其可用吞吐成比例，后缀一定非空。
    // 复用 QH 后 H/O 约 14:5，H/Prepare 约 3:2；按同一阶段代价估算两个交叠窗口。
    const uint64_t prefix = chunks * (14 * idle) / (5 * cores + 14 * idle);
    if (prefix == 0) return p;
    const auto &h = t.hTiling;
    const auto &o = t.oTiling;
    if (o.vWorkspaceOffset < 0 || o.maskWorkspaceOffset < o.vWorkspaceOffset ||
        h.kDecayWorkspaceOffset < o.vWorkspaceOffset || h.hWorkspaceOffset < h.kDecayWorkspaceOffset ||
        static_cast<uint64_t>(h.hWorkspaceOffset) > t.scratchBytes) return p;
    const uint64_t slotBytes = static_cast<uint64_t>(h.hWorkspaceOffset - h.kDecayWorkspaceOffset);
    const uint64_t maskEnd = static_cast<uint64_t>(o.maskWorkspaceOffset - o.vWorkspaceOffset) +
                             kChunkSize * kChunkSize * sizeof(float);
    if (maskEnd > slotBytes) return p;
    p.firstCore = static_cast<uint32_t>(active);
    p.count = static_cast<uint32_t>(prefix);
    p.total = static_cast<uint32_t>(chunks);
    p.shift = static_cast<uint64_t>(h.kDecayWorkspaceOffset - o.vWorkspaceOffset);
    // H 的首段还会预取第 prefix 块，至少要先生产 prefix+1 个块。
    // Prepare 使用首段 scratch；有效范围需完全落在 H 首个工作槽之前。
    if (h.vWorkspaceOffset >= 0 && t.prepareTiling.userWorkspaceBytes <= static_cast<uint64_t>(h.vWorkspaceOffset) &&
        (prefix + 1) * 8 <= chunks * 7) {
        const uint64_t limit = chunks - prefix - 1;
        const uint64_t budget = t.batch * prefix * (3 * idle) / (2 * cores);
        p.latePrepare = static_cast<uint32_t>(budget < limit ? budget : limit);
    }
    return p;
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

__aicore__ inline void Run(Features::Buffers &x, GM_ADDR v, GM_ADDR initialState, GM_ADDR output,
                          GM_ADDR finalState, GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR q = x.q;
    GM_ADDR k = x.k;
    GM_ADDR g = x.g;
    GM_ADDR beta = x.beta;
    GM_ADDR cuSeqlens = x.cu;
    GM_ADDR indices = x.indices;
    const auto &t = *reinterpret_cast<const __gm__ FlashGdnFwdTilingData *>(tiling);
    if (!ValidContract(t)) return;
    if ((t.isVarlen && (cuSeqlens == nullptr || indices == nullptr)) ||
        (t.hasInitialState && initialState == nullptr)) return;
    GM_ADDR user = AscendC::GetUserWorkspace(workspace);
    if (t.stageLimit == 0 && t.cubeCores > 1) {
        RunStream(t, x, v, initialState, output, finalState, user);
        return;
    }
    // Prepare has a native token-major K/V implementation. Only mixed K/V storage
    // or original token-major scalar gates need workspace conversion.
    const uint64_t kvMask = t.tokenMajorMask & 6;
    const uint64_t scalarCopies = (t.tokenMajorMask & 30) == 30 || t.tokenMajorMask == 24
        ? 0 : (t.tokenMajorMask & 24);
    const uint64_t copies = scalarCopies | (kvMask == 6 ? 0 : kvMask);
    if (copies) {
        MaterializeFullInputs(t, user, copies, k, v, g, beta);
        FinishStage();
    }
    GM_ADDR kForPrepare = (copies & 2) ? user + t.kOffset : k;
    GM_ADDR vForPrepare = (copies & 4) ? user + t.vOffset : v;
    GM_ADDR gHead = (copies & 8) ? user + t.rawGOffset : g;
    GM_ADDR betaHead = (copies & 16) ? user + t.betaOffset : beta;
    const OutputPrefix prefix = PlanOutputPrefix(t);
    PrepareFullDomain(t, user, q, kForPrepare, vForPrepare, gHead, betaHead, cuSeqlens, indices,
                      prefix.latePrepare);
    if (t.stageLimit == 1) { AscendC::PipeBarrier<PIPE_ALL>(); return; }
    FinishStage();
    if (t.hasEmptySequences) StoreEmptyStates(t, cuSeqlens, initialState, finalState);
    GM_ADDR betaForH = (t.tokenMajorMask & 16) ? user + t.betaOffset : beta;
    StateFullDomain(t, user, q, k, vForPrepare, betaForH, t.tokenMajorMask & ~copies & ~uint64_t{16},
                    cuSeqlens, indices, initialState, finalState, prefix.count);
    if (t.stageLimit == 2) { AscendC::PipeBarrier<PIPE_ALL>(); return; }
    if (prefix.count) {
        uint32_t group = AscendC::GetBlockIdx();
        if ASCEND_IS_AIV { group /= AscendC::GetSubBlockNum(); }
        if (group >= prefix.firstCore) {
            // 本组已完成 H 事件回收，其他组的状态仍在各自 UB 中。
            AscendC::PipeBarrier<PIPE_ALL>();
            if (prefix.latePrepare) {
                PrepareFullDomain(t, user, q, kForPrepare, vForPrepare, gHead, betaHead, cuSeqlens, indices,
                                  prefix.latePrepare, prefix.firstCore);
            }
            // 与正在执行 H 的活跃组会合。之后 H 可读全部尾段，O 可读全部前缀。
            AscendC::SyncAll<false>();
            OutputFullDomain(t, user, q, k, cuSeqlens, indices, output, 0, prefix.count,
                             prefix.firstCore, user + t.scratchOffset + prefix.shift);
        }
    }
    FinishStage();
    OutputFullDomain(t, user, q, k, cuSeqlens, indices, output, prefix.count, prefix.total - prefix.count);
    // 无后续共享 workspace 消费者；保留本核退休，内核完成负责全部物理核的完成。
    AscendC::PipeBarrier<PIPE_ALL>();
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
    FlashGdn::Features::Buffers x{q, k, g, beta, cu_seqlens, chunk_indices, a_log, dt_bias,
                                 g_cumsum, a, beta_eff, h, q_hat, k_hat, q_rstd, k_rstd, nullptr};
    FlashGdn::Run(x, v, initial_state, o, final_state, workspace, tiling);
}
#endif
