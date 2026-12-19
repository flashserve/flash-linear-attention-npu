#ifndef CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_REDUCE_H
#define CHUNK_GATED_DELTA_RULE_BWD_FINALIZE_ARCH92_REDUCE_H
#include "chunk_gated_delta_rule_bwd_finalize_vf.h"
namespace GDN::FinalizeArch92 {
template <typename DT, bool USE_QK_L2NORM>
__aicore__ inline void ReduceSplitGva(
    GM_ADDR q, GM_ADDR k, GM_ADDR qRstd, GM_ADDR kRstd,
    GM_ADDR dq, GM_ADDR dk, GM_ADDR partialQ, GM_ADDR partialK,
    GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    const ChunkGatedDeltaRuleBwdFinalizeTilingData &t)
{
    const int64_t core = AscendC::GetBlockIdx();
    const int64_t cores = AscendC::GetBlockNum();
    const int64_t tasks = t.totalChunkNum * t.HK;
    if (core >= tasks) { return; }
    constexpr uint32_t E = 64 * 128;
    constexpr uint32_t BYTES = E * sizeof(DT);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, 6 * BYTES + 2 * 64 * sizeof(float));
    auto aq = arena.GetWithOffset<DT>(E, 0);
    auto ak = arena.GetWithOffset<DT>(E, BYTES);
    auto pq = arena.GetWithOffset<DT>(E, 2 * BYTES);
    auto pk = arena.GetWithOffset<DT>(E, 3 * BYTES);
    auto nq = arena.GetWithOffset<DT>(E, 4 * BYTES);
    auto nk = arena.GetWithOffset<DT>(E, 5 * BYTES);
    auto rq = arena.GetWithOffset<float>(64, 6 * BYTES);
    auto rk = arena.GetWithOffset<float>(64, 6 * BYTES + 64 * sizeof(float));
    AscendC::GlobalTensor<DT> qGm, kGm, dqGm, dkGm, partialQGm, partialKGm;
    AscendC::GlobalTensor<float> qrGm, krGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(q));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(k));
    dqGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dq));
    dkGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(dk));
    partialQGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(partialQ));
    partialKGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT *>(partialK));
    if constexpr (USE_QK_L2NORM) {
        qrGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(qRstd));
        krGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kRstd));
    }
    const auto loaded = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
    const auto scratchFree = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
    const auto outputReady = pipe.AllocEventID<AscendC::HardEvent::V_MTE3>();
    const auto outputFree = pipe.AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(outputFree);
    for (int64_t task = core; task < tasks; task += cores) {
        ChunkInfo chunk;
        GetChunkInfo(task / t.HK, cuSeqlens, chunkIndices, t, chunk);
        if (!chunk.valid) { continue; }
        const int64_t hk = task % t.HK;
        const uint32_t elems = static_cast<uint32_t>(chunk.chunkLen * t.K);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(outputFree);
        for (int64_t r = 0; r < t.headRatio; ++r) {
            const int64_t hv = hk * t.headRatio + r;
            const int64_t offset = ((task / t.HK) * t.HV + hv) * E;
            if (r == 0) {
                AscendC::DataCopy(aq, partialQGm[offset], elems);
                AscendC::DataCopy(ak, partialKGm[offset], elems);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
                AscendC::DataCopy(pq, partialQGm[offset], elems);
                AscendC::DataCopy(pk, partialKGm[offset], elems);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
            if (r != 0) {
                Stage15AccumulateVF<DT>(
                    reinterpret_cast<__ubuf__ DT *>(aq.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ DT *>(ak.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ DT *>(pq.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ DT *>(pk.GetPhyAddr()),
                    static_cast<uint16_t>(chunk.chunkLen));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
            }
        }
        const int64_t qOffset = t.layout == FinalizeLayout::BSND
            ? ((chunk.bIdx * t.T + chunk.tokenStart) * t.HK + hk) * t.K
            : ((chunk.bIdx * t.HK + hk) * t.T + chunk.tokenStart) * t.K;
        if constexpr (USE_QK_L2NORM) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
            if (t.layout == FinalizeLayout::BSND) {
                const AscendC::DataCopyExtParams input = {
                    static_cast<uint16_t>(chunk.chunkLen), static_cast<uint32_t>(t.K * sizeof(DT)),
                    static_cast<uint32_t>((t.HK - 1) * t.K * sizeof(DT)), 0, 0};
                AscendC::DataCopyPad(nq, qGm[qOffset], input, {false, 0, 0, 0});
                AscendC::DataCopyPad(nk, kGm[qOffset], input, {false, 0, 0, 0});
            } else {
                AscendC::DataCopy(nq, qGm[qOffset], elems);
                AscendC::DataCopy(nk, kGm[qOffset], elems);
            }
            const int64_t ro = (chunk.bIdx * t.HK + hk) * t.T + chunk.tokenStart;
            const AscendC::DataCopyExtParams small = {
                1, static_cast<uint32_t>(chunk.chunkLen * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(rq, qrGm[ro], small, {false, 0, 0, 0});
            AscendC::DataCopyPad(rk, krGm[ro], small, {false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
            Stage15NormVF<DT>(
                reinterpret_cast<__ubuf__ DT *>(aq.GetPhyAddr()),
                reinterpret_cast<__ubuf__ DT *>(ak.GetPhyAddr()),
                reinterpret_cast<__ubuf__ DT *>(nq.GetPhyAddr()),
                reinterpret_cast<__ubuf__ DT *>(nk.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float *>(rq.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float *>(rk.GetPhyAddr()),
                static_cast<uint16_t>(chunk.chunkLen));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady);
        if (t.layout == FinalizeLayout::BSND) {
            const AscendC::DataCopyExtParams output = {
                static_cast<uint16_t>(chunk.chunkLen), static_cast<uint32_t>(t.K * sizeof(DT)), 0,
                static_cast<uint32_t>((t.HK - 1) * t.K * sizeof(DT)), 0};
            AscendC::DataCopyPad(dqGm[qOffset], aq, output);
            AscendC::DataCopyPad(dkGm[qOffset], ak, output);
        } else {
            const AscendC::DataCopyExtParams output = {
                1, static_cast<uint32_t>(elems * sizeof(DT)), 0, 0, 0};
            AscendC::DataCopyPad(dqGm[qOffset], aq, output);
            AscendC::DataCopyPad(dkGm[qOffset], ak, output);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(outputFree);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(outputFree);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(loaded);
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(scratchFree);
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(outputReady);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(outputFree);
}
} // namespace GDN::FinalizeArch92
#endif
