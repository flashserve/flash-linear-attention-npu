// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#include "../../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/fast_cube_kv256.h"
#include "../chunk_kda_bwd_recompute_struct.h"

namespace KDA::Arch22 {

constexpr uint64_t RECOMPUTE_KV256_SLOT_BYTES = 128ULL * 1024ULL; // 64KB w_rhs + 64KB u_rhs
constexpr uint64_t RECOMPUTE_KV256_BLOCK_BYTES = 2ULL * RECOMPUTE_KV256_SLOT_BYTES;

__aicore__ inline void RecomputeKv256Coords(const KDA::ChunkKdaBwdRecomputeTilingData &t,
                                            GM_ADDR cu, GM_ADDR indices, uint64_t chunk,
                                            uint64_t &begin, uint64_t &end, uint64_t &batch) {
    const uint64_t perBatch = static_cast<uint64_t>((t.T + 63) / 64);
    batch = t.isVariable ? 0ULL : (chunk / perBatch);
    begin = (t.isVariable ? chunk : (chunk % perBatch)) * 64ULL;
    end = static_cast<uint64_t>(t.T);
    if (t.isVariable) {
        AscendC::GlobalTensor<int64_t> ix, seq;
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(indices));
        seq.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cu));
        const int64_t s = ix.GetValue(chunk * 2);
        const int64_t local = ix.GetValue(chunk * 2 + 1);
        begin = static_cast<uint64_t>(seq.GetValue(s) + local * 64);
        end = static_cast<uint64_t>(seq.GetValue(s + 1));
    }
}

template <class ValueT, class GateT>
__aicore__ inline void RunRecomputeKv256(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a,
    GM_ADDR aLog, GM_ADDR bias, GM_ADDR cu, GM_ADDR indices,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR gk,
    GM_ADDR workspace, const KDA::ChunkKdaBwdRecomputeTilingData &t) {
    using namespace AscendC;
    constexpr uint16_t READY_BASE = 0;
    constexpr uint16_t FREE_BASE = 2;
    const uint64_t totalTasks = static_cast<uint64_t>(t.chunkNum) * static_cast<uint64_t>(t.Hv);
    const uint64_t stride = static_cast<uint64_t>(t.usedAic);
    const bool valueTm = (t.reserved & 4) != 0;
    const bool gateTm = ((t.reserved & 1) != 0) && (t.useGateInKernel != 0);
    const bool useExp2 = (t.useExp2 != 0);
    const bool useGate = (t.useGateInKernel != 0);
    const uint32_t lbBits = static_cast<uint32_t>(t.lowerBoundBits);
    const float lowerBound = *reinterpret_cast<const float *>(&lbBits);

    if ASCEND_IS_AIV {
        const uint32_t block = GetBlockIdx() / GetSubBlockNum();
        const uint32_t lane = GetSubBlockIdx();
        const uint32_t colBase = lane * 128U; // Lane 0: [0..127], Lane 1: [128..255]
        GM_ADDR blockWs = workspace + static_cast<uint64_t>(block) * RECOMPUTE_KV256_BLOCK_BYTES;

        TPipe pipe;
        TBuf<TPosition::VECCALC> gkBuf, bufA, bufB, bufC, tmp1, tmp2, rawBuf, out1, out2, metaBuf;
        pipe.InitBuffer(gkBuf, 64 * 128 * 4);   // 32 KiB
        pipe.InitBuffer(bufA, 16 * 128 * 4);    // 8 KiB
        pipe.InitBuffer(bufB, 16 * 128 * 4);    // 8 KiB
        pipe.InitBuffer(bufC, 16 * 128 * 4);    // 8 KiB
        pipe.InitBuffer(tmp1, 16 * 128 * 4);    // 8 KiB
        pipe.InitBuffer(tmp2, 16 * 128 * 4);    // 8 KiB
        pipe.InitBuffer(rawBuf, 16 * 128 * 4);  // 8 KiB
        pipe.InitBuffer(out1, 16 * 128 * 4);    // 8 KiB
        pipe.InitBuffer(out2, 16 * 128 * 4);    // 8 KiB
        pipe.InitBuffer(metaBuf, 4096);         // 4 KiB: beta[64], betaBrcb[512], bias[128], lastG[128], accum[128], sc[16]

        auto gkL = gkBuf.Get<float>();
        auto qL = bufA.Get<float>();
        auto kL = bufB.Get<float>();
        auto vL = bufC.Get<float>();
        auto t1 = tmp1.Get<float>();
        auto t2 = tmp2.Get<float>();
        auto rawF = rawBuf.Get<float>();
        auto o1 = out1.Get<float>();
        auto o2 = out2.Get<float>();
        auto meta = metaBuf.Get<float>();
        auto betaL = meta;             // [0..63]
        auto betaBrcb = meta[64];      // [64..575]
        auto biasL = meta[576];        // [576..703]
        auto lastGL = meta[704];       // [704..831]
        auto accumL = meta[832];       // [832..959]
        auto scL = meta[960];          // [960..975]

        const event_t evMte2V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
        const event_t evVMte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
        const event_t evVMte3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
        const event_t evMte3V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
        const event_t evMte3Mte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());
        const event_t evVS = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_S>());

        GlobalTensor<float> qGm, kGm, betaGm, aLogGm, biasGm, qgGm, kgGm, gkGm;
        GlobalTensor<ValueT> vGm;
        GlobalTensor<GateT> gGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ ValueT *>(v));
        gGm.SetGlobalBuffer(reinterpret_cast<__gm__ GateT *>(g));
        betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
        if (t.hasALog) aLogGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
        if (t.hasDtBias) biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bias));
        qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(qg));
        kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kg));
        gkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gk));

        uint64_t iter = 0;
        for (uint64_t task = block; task < totalTasks; task += stride, ++iter) {
            const uint64_t chunk = task / static_cast<uint64_t>(t.Hv);
            const uint64_t head = task % static_cast<uint64_t>(t.Hv);
            uint64_t begin = 0, end = 0, batch = 0;
            RecomputeKv256Coords(t, cu, indices, chunk, begin, end, batch);
            const uint32_t rows = (end - begin < 64ULL) ? static_cast<uint32_t>(end - begin) : 64U;
            const uint64_t token = (batch * static_cast<uint64_t>(t.Hv) + head) * static_cast<uint64_t>(t.T) + begin;
            const uint64_t tm = (batch * static_cast<uint64_t>(t.T) + begin) * static_cast<uint64_t>(t.Hv) + head;
            const uint64_t gBase = (gateTm ? tm : token) * 256ULL + colBase;
            const uint32_t gRowStride = static_cast<uint32_t>(gateTm ? (t.Hv * 256) : 256);
            const uint64_t vBase = (valueTm ? tm : token) * 256ULL + colBase;
            const uint32_t vRowStride = static_cast<uint32_t>(valueTm ? (t.Hv * 256) : 256);
            const uint64_t tokBase = token * 256ULL + colBase;

            // 1. Load beta[0..rows-1] and optional bias/aLog once per chunk
            Duplicate(betaL, 0.0f, 64);
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
            {
                DataCopyExtParams bc{1, rows * 4U, 0, 0, 0};
                DataCopyPadExtParams<float> bp{true, 0, static_cast<uint8_t>(((rows + 7U) & ~7U) - rows), 0.0f};
                DataCopyPad(betaL, betaGm[token], bc, bp);
            }
            float aVal = 1.0f;
            if (useGate && t.hasDtBias) {
                DataCopyExtParams bc{1, 128U * 4U, 0, 0, 0};
                DataCopyPadExtParams<float> bp{false, 0, 0, 0.0f};
                DataCopyPad(biasL, biasGm[head * 256ULL + colBase], bc, bp);
            }
            if (useGate && t.hasALog) {
                DataCopyExtParams ac{1, 4U, 0, 0, 0};
                DataCopyPadExtParams<float> ap{true, 0, 7, 0.0f};
                DataCopyPad(scL, aLogGm[head], ac, ap);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            Brcb(betaBrcb, betaL, 8, {1, 8});
            if (useGate && t.hasALog) {
                Exp(scL, scL, 8);
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                aVal = scL.GetValue(0);
            }
            if (useGate) {
                Duplicate(accumL, 0.0f, 128);
            }
            PipeBarrier<PIPE_V>();

            // 2. Load g and build gk[0..rows-1, colBase..colBase+127] in 16-row batches
            for (uint32_t r0 = 0; r0 < rows; r0 += 16U) {
                const uint32_t cnt = (rows - r0 < 16U) ? (rows - r0) : 16U;
                const uint32_t elems = cnt * 128U;
                SetFlag<HardEvent::V_MTE2>(evVMte2);
                WaitFlag<HardEvent::V_MTE2>(evVMte2);
                if constexpr (sizeof(GateT) == 4) {
                    DataCopyExtParams gc{static_cast<uint16_t>(cnt), 128U * 4U,
                                         static_cast<uint32_t>((gRowStride - 128U) * 4U), 0, 0};
                    DataCopyPadExtParams<float> gp{false, 0, 0, 0.0f};
                    DataCopyPad(t1, gGm[gBase + uint64_t(r0) * gRowStride], gc, gp);
                } else {
                    auto gRaw = rawF.ReinterpretCast<GateT>();
                    DataCopyExtParams gc{static_cast<uint16_t>(cnt), static_cast<uint32_t>(128U * sizeof(GateT)),
                                         static_cast<uint32_t>((gRowStride - 128U) * sizeof(GateT)), 0, 0};
                    DataCopyPadExtParams<GateT> gp{false, 0, 0, GateT(0)};
                    DataCopyPad(gRaw, gGm[gBase + uint64_t(r0) * gRowStride], gc, gp);
                }
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);
                if constexpr (sizeof(GateT) != 4) {
                    Cast(t1, rawF.ReinterpretCast<GateT>(), RoundMode::CAST_NONE, elems);
                    PipeBarrier<PIPE_V>();
                }
                if (useGate) {
                    if (t.hasDtBias) {
                        Add(t1[0], t1[0], biasL[0], 64, static_cast<uint8_t>(cnt), {1, 1, 1, 16, 16, 0});
                        Add(t1[64], t1[64], biasL[64], 64, static_cast<uint8_t>(cnt), {1, 1, 1, 16, 16, 0});
                        PipeBarrier<PIPE_V>();
                    }
                    Muls(t1, t1, aVal, elems);
                    PipeBarrier<PIPE_V>();
                    // stable sigmoid: exp(min(x,0)) / (1 + exp(-abs(x)))
                    Abs(t2, t1, elems);
                    PipeBarrier<PIPE_V>();
                    Muls(t2, t2, -1.0f, elems);
                    PipeBarrier<PIPE_V>();
                    Exp(t2, t2, elems);
                    PipeBarrier<PIPE_V>();
                    Adds(t2, t2, 1.0f, elems);
                    PipeBarrier<PIPE_V>();
                    Mins(t1, t1, 0.0f, elems);
                    PipeBarrier<PIPE_V>();
                    Exp(t1, t1, elems);
                    PipeBarrier<PIPE_V>();
                    Div(t1, t1, t2, elems);
                    PipeBarrier<PIPE_V>();
                    Muls(t1, t1, useExp2 ? (lowerBound * 1.4426950408889634f) : lowerBound, elems);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0; r < cnt; ++r) {
                        Add(accumL, accumL, t1[r * 128U], 128);
                        PipeBarrier<PIPE_V>();
                        Adds(gkL[(r0 + r) * 128U], accumL, 0.0f, 128);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    Adds(gkL[r0 * 128U], t1, 0.0f, elems);
                    PipeBarrier<PIPE_V>();
                }
            }
            // Write gk[0..rows-1, colBase..colBase+127] in one bulk DMA
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);
            {
                DataCopyExtParams wc{static_cast<uint16_t>(rows), 128U * 4U, 0, 128U * 4U, 0};
                DataCopyPad(gkGm[tokBase], gkL, wc);
            }
            // Copy lastG = gk[rows - 1]
            Adds(lastGL, gkL[(rows - 1U) * 128U], 0.0f, 128);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);

            // 3. Wait for ping-pong workspace slot to be free before writing w_rhs / u_rhs
            const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
            if (iter >= 2ULL) {
                CrossCoreWaitFlag<0x2, PIPE_MTE3>(FREE_BASE + slot);
            }
            GlobalTensor<float> wRhsGm, uRhsGm;
            wRhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(blockWs + slot * RECOMPUTE_KV256_SLOT_BYTES));
            uRhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(blockWs + slot * RECOMPUTE_KV256_SLOT_BYTES + 65536ULL));

            const float expScale = useExp2 ? 0.6931471805599453f : 1.0f;
            for (uint32_t r0 = 0; r0 < 64U; r0 += 16U) {
                const uint32_t cnt = (rows > r0) ? ((rows - r0 < 16U) ? (rows - r0) : 16U) : 0U;
                if (cnt == 0U) {
                    Duplicate(o1, 0.0f, 16 * 128);
                    SetFlag<HardEvent::V_MTE3>(evVMte3);
                    WaitFlag<HardEvent::V_MTE3>(evVMte3);
                    DataCopyExtParams zc{16, 128U * 4U, 0, 128U * 4U, 0};
                    DataCopyPad(wRhsGm[r0 * 256U + colBase], o1, zc);
                    DataCopyPad(uRhsGm[r0 * 256U + colBase], o1, zc);
                    SetFlag<HardEvent::MTE3_V>(evMte3V);
                    WaitFlag<HardEvent::MTE3_V>(evMte3V);
                    continue;
                }
                const uint32_t elems = cnt * 128U;
                SetFlag<HardEvent::V_MTE2>(evVMte2);
                WaitFlag<HardEvent::V_MTE2>(evVMte2);
                {
                    DataCopyExtParams fcp{static_cast<uint16_t>(cnt), 128U * 4U, 128U * 4U, 0, 0};
                    DataCopyPadExtParams<float> fpad{false, 0, 0, 0.0f};
                    DataCopyPad(qL, qGm[tokBase + uint64_t(r0) * 256ULL], fcp, fpad);
                    DataCopyPad(kL, kGm[tokBase + uint64_t(r0) * 256ULL], fcp, fpad);
                    if constexpr (sizeof(ValueT) == 4) {
                        DataCopyExtParams vcp{static_cast<uint16_t>(cnt), 128U * 4U,
                                              static_cast<uint32_t>((vRowStride - 128U) * 4U), 0, 0};
                        DataCopyPad(vL, vGm[vBase + uint64_t(r0) * vRowStride], vcp, fpad);
                    } else {
                        auto vRaw = rawF.ReinterpretCast<ValueT>();
                        DataCopyExtParams vcp{static_cast<uint16_t>(cnt), static_cast<uint32_t>(128U * sizeof(ValueT)),
                                              static_cast<uint32_t>((vRowStride - 128U) * sizeof(ValueT)), 0, 0};
                        DataCopyPadExtParams<ValueT> vpad{false, 0, 0, ValueT(0)};
                        DataCopyPad(vRaw, vGm[vBase + uint64_t(r0) * vRowStride], vcp, vpad);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);
                if constexpr (sizeof(ValueT) != 4) {
                    Cast(vL, rawF.ReinterpretCast<ValueT>(), RoundMode::CAST_NONE, elems);
                }

                // exp(gk)
                if (useExp2) {
                    Muls(t1, gkL[r0 * 128U], expScale, elems);
                    PipeBarrier<PIPE_V>();
                    Exp(t1, t1, elems);
                } else {
                    Exp(t1, gkL[r0 * 128U], elems);
                }
                PipeBarrier<PIPE_V>();

                // qg = q * exp(gk), w_rhs = k * exp(gk) * beta
                Mul(o1, qL, t1, elems);
                Mul(o2, kL, t1, elems);
                PipeBarrier<PIPE_V>();
                Mul(o2[0], o2[0], betaBrcb[r0 * 8U], 64, static_cast<uint8_t>(cnt), {1, 1, 0, 16, 16, 1});
                Mul(o2[64], o2[64], betaBrcb[r0 * 8U], 64, static_cast<uint8_t>(cnt), {1, 1, 0, 16, 16, 1});
                if (cnt < 16U) {
                    PipeBarrier<PIPE_V>();
                    Duplicate(o2[elems], 0.0f, (16U - cnt) * 128U);
                }
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                {
                    DataCopyExtParams wc{static_cast<uint16_t>(cnt), 128U * 4U, 0, 128U * 4U, 0};
                    DataCopyExtParams wsCp{16, 128U * 4U, 0, 128U * 4U, 0};
                    DataCopyPad(qgGm[tokBase + uint64_t(r0) * 256ULL], o1, wc);
                    DataCopyPad(wRhsGm[r0 * 256U + colBase], o2, wsCp);
                }
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);

                // kg = k * exp(lastG - gk), u_rhs = v * beta
                Sub(t2[0], lastGL[0], gkL[r0 * 128U], 64, static_cast<uint8_t>(cnt), {1, 1, 1, 16, 0, 16});
                Sub(t2[64], lastGL[64], gkL[r0 * 128U + 64U], 64, static_cast<uint8_t>(cnt), {1, 1, 1, 16, 0, 16});
                PipeBarrier<PIPE_V>();
                if (useExp2) {
                    Muls(t2, t2, expScale, elems);
                    PipeBarrier<PIPE_V>();
                }
                Exp(t2, t2, elems);
                PipeBarrier<PIPE_V>();
                Mul(o1, kL, t2, elems);
                Mul(o2[0], vL[0], betaBrcb[r0 * 8U], 64, static_cast<uint8_t>(cnt), {1, 1, 0, 16, 16, 1});
                Mul(o2[64], vL[64], betaBrcb[r0 * 8U], 64, static_cast<uint8_t>(cnt), {1, 1, 0, 16, 16, 1});
                if (cnt < 16U) {
                    PipeBarrier<PIPE_V>();
                    Duplicate(o2[elems], 0.0f, (16U - cnt) * 128U);
                }
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                {
                    DataCopyExtParams wc{static_cast<uint16_t>(cnt), 128U * 4U, 0, 128U * 4U, 0};
                    DataCopyExtParams wsCp{16, 128U * 4U, 0, 128U * 4U, 0};
                    DataCopyPad(kgGm[tokBase + uint64_t(r0) * 256ULL], o1, wc);
                    DataCopyPad(uRhsGm[r0 * 256U + colBase], o2, wsCp);
                }
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);
                SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(READY_BASE + slot);
        }

        // Drain outstanding FREE credits from AIC so cross-core flags stay clean.
        for (uint64_t i = (iter > 2ULL ? iter - 2ULL : 0ULL); i < iter; ++i) {
            CrossCoreWaitFlag<0x2, PIPE_MTE3>(FREE_BASE + static_cast<uint16_t>(i & 1ULL));
        }
        pipe.ReleaseEventID<HardEvent::MTE2_V>(evMte2V);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(evVMte2);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(evVMte3);
        pipe.ReleaseEventID<HardEvent::MTE3_V>(evMte3V);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(evMte3Mte2);
        pipe.ReleaseEventID<HardEvent::V_S>(evVS);
    }

    if ASCEND_IS_AIC {
        const uint32_t block = GetBlockIdx();
        GM_ADDR blockWs = workspace + static_cast<uint64_t>(block) * RECOMPUTE_KV256_BLOCK_BYTES;
        Pipeline64::FastCube cube;
        cube.Init();

        uint64_t iter = 0;
        for (uint64_t task = block; task < totalTasks; task += stride, ++iter) {
            const uint64_t chunk = task / static_cast<uint64_t>(t.Hv);
            const uint64_t head = task % static_cast<uint64_t>(t.Hv);
            uint64_t begin = 0, end = 0, batch = 0;
            RecomputeKv256Coords(t, cu, indices, chunk, begin, end, batch);
            const uint32_t rows = (end - begin < 64ULL) ? static_cast<uint32_t>(end - begin) : 64U;
            const uint64_t token = (batch * static_cast<uint64_t>(t.Hv) + head) * static_cast<uint64_t>(t.T) + begin;
            const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
            const uint64_t wRhsAddr = reinterpret_cast<uint64_t>(blockWs) + slot * RECOMPUTE_KV256_SLOT_BYTES;
            const uint64_t uRhsAddr = wRhsAddr + 65536ULL;
            const uint64_t aAddr = reinterpret_cast<uint64_t>(a) + token * 64ULL * 4ULL;
            const uint64_t wOutAddr = reinterpret_cast<uint64_t>(w) + token * 256ULL * 4ULL;
            const uint64_t uOutAddr = reinterpret_cast<uint64_t>(u) + token * 256ULL * 4ULL;

            CrossCoreWaitFlag<0x2, PIPE_MTE2>(READY_BASE + slot);
            // Pin Akk[64, 64] in resident L1 across all 4 (64x128x64) GEMMs
            cube.BeginRes();
            cube.LoadRes(0, aAddr, rows, 64, 64, 64, 64, true);
            cube.ReadyRes();

            // w = Akk @ w_rhs (2 tiles of 64x128)
            cube.Gemm(0, 0, false, true, 0, 0,
                      wRhsAddr, 256, false, true, 0, 0,
                      wOutAddr, 256, true,
                      64, 128, 64, rows, 128, 64);
            cube.Gemm(0, 0, false, true, 0, 0,
                      wRhsAddr + 128ULL * 4ULL, 256, false, true, 0, 0,
                      wOutAddr + 128ULL * 4ULL, 256, true,
                      64, 128, 64, rows, 128, 64);
            // u = Akk @ u_rhs (2 tiles of 64x128)
            cube.Gemm(0, 0, false, true, 0, 0,
                      uRhsAddr, 256, false, true, 0, 0,
                      uOutAddr, 256, true,
                      64, 128, 64, rows, 128, 64);
            cube.Gemm(0, 0, false, true, 0, 0,
                      uRhsAddr + 128ULL * 4ULL, 256, false, true, 0, 0,
                      uOutAddr + 128ULL * 4ULL, 256, true,
                      64, 128, 64, rows, 128, 64);
            cube.EndRes();
            CrossCoreSetFlag<0x2, PIPE_MTE2>(FREE_BASE + slot);
        }
        cube.End();
    }
}

__aicore__ inline void FlushSmallCubeSlot(
    const KDA::ChunkKdaBwdRecomputeTilingData &t, GM_ADDR cu, GM_ADDR indices,
    GM_ADDR blockWs, AscendC::GlobalTensor<float> &wGm, AscendC::GlobalTensor<float> &uGm,
    AscendC::LocalTensor<float> &o1, AscendC::LocalTensor<float> &o2,
    uint64_t prevTask, uint32_t s, uint32_t K, uint32_t V, uint32_t Kp, uint32_t Vp,
    uint32_t halfK, uint32_t halfV, uint32_t colK, uint32_t colV,
    uint32_t nK, uint32_t nV, uint32_t ubStrideKF, uint32_t ubStrideVF,
    bool padK, bool padV, event_t evVMte2, event_t evMte2Mte3, event_t evMte3Mte2, event_t evMte3V) {
    using namespace AscendC;
    const uint64_t pChunk = prevTask / static_cast<uint64_t>(t.Hv);
    const uint64_t pHead = prevTask % static_cast<uint64_t>(t.Hv);
    uint64_t pBegin = 0, pEnd = 0, pBatch = 0;
    RecomputeKv256Coords(t, cu, indices, pChunk, pBegin, pEnd, pBatch);
    const uint32_t pRows = (pEnd - pBegin < 64ULL) ? static_cast<uint32_t>(pEnd - pBegin) : 64U;
    const uint64_t pTok = (pBatch * static_cast<uint64_t>(t.Hv) + pHead) * static_cast<uint64_t>(t.T) + pBegin;
    GlobalTensor<float> wTmpGm, uTmpGm;
    wTmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(blockWs + s * RECOMPUTE_KV256_SLOT_BYTES + 65536ULL));
    uTmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(blockWs + s * RECOMPUTE_KV256_SLOT_BYTES + 98304ULL));
    SetFlag<HardEvent::V_MTE2>(evVMte2);
    WaitFlag<HardEvent::V_MTE2>(evVMte2);
    for (uint32_t r0 = 0; r0 < pRows; r0 += 16U) {
        const uint32_t cnt = (pRows - r0 < 16U) ? (pRows - r0) : 16U;
        DataCopyPadExtParams<float> npad{false, 0, 0, 0.0f};
        if (padK) {
            DataCopyExtParams rcp{static_cast<uint16_t>(cnt), halfK * 4U, halfK * 4U, 0, 0};
            DataCopyPad(o1, wTmpGm[r0 * Kp + colK], rcp, npad);
        }
        if (padV) {
            DataCopyExtParams rcp{static_cast<uint16_t>(cnt), halfV * 4U, halfV * 4U, 0, 0};
            DataCopyPad(o2, uTmpGm[r0 * Vp + colV], rcp, npad);
        }
        SetFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
        WaitFlag<HardEvent::MTE2_MTE3>(evMte2Mte3);
        if (padK) {
            DataCopyExtParams wcp{static_cast<uint16_t>(cnt), nK * 4U, ubStrideKF, (K - nK) * 4U, 0};
            DataCopyPad(wGm[pTok * K + uint64_t(r0) * K + colK], o1, wcp);
        }
        if (padV) {
            DataCopyExtParams wcp{static_cast<uint16_t>(cnt), nV * 4U, ubStrideVF, (V - nV) * 4U, 0};
            DataCopyPad(uGm[pTok * V + uint64_t(r0) * V + colV], o2, wcp);
        }
        SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
        WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
    }
    SetFlag<HardEvent::MTE3_V>(evMte3V);
    WaitFlag<HardEvent::MTE3_V>(evMte3V);
}

// General Cube+Vector recompute for K in {60, 64, 100, 128} and V in {32, 60, 64, 100, 128}.
// Supports safe_gate=True (sigmoid), safe_gate=False (softplus), and use_gate=False.
template <class ValueT, class GateT>
__aicore__ inline void RunRecomputeSmallCube(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a,
    GM_ADDR aLog, GM_ADDR bias, GM_ADDR cu, GM_ADDR indices,
    GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg, GM_ADDR gk,
    GM_ADDR workspace, const KDA::ChunkKdaBwdRecomputeTilingData &t) {
    using namespace AscendC;
    constexpr uint16_t READY_BASE = 0;
    constexpr uint16_t FREE_BASE = 2;
    const uint32_t K = static_cast<uint32_t>(t.K);
    const uint32_t V = static_cast<uint32_t>(t.V);
    const uint32_t Kp = (K + 31U) & ~31U; // 64 for 60/64, 128 for 100/128
    const uint32_t Vp = (V + 31U) & ~31U; // 32 for 32, 64 for 60/64, 128 for 100/128
    const uint32_t halfK = Kp / 2U;       // 32 or 64 (multiple of 16)
    const uint32_t halfV = Vp / 2U;       // 16, 32, or 64 (multiple of 16)
    const uint8_t kBlk = static_cast<uint8_t>(halfK / 8U);
    const uint8_t vBlk = static_cast<uint8_t>(halfV / 8U);
    const bool padK = (K != Kp);
    const bool padV = (V != Vp);
    const bool padOut = padK || padV;
    const uint64_t totalTasks = static_cast<uint64_t>(t.chunkNum) * static_cast<uint64_t>(t.Hv);
    const uint64_t stride = static_cast<uint64_t>(t.usedAic);
    const bool valueTm = (t.reserved & 4) != 0;
    const bool gateTm = ((t.reserved & 1) != 0) && (t.useGateInKernel != 0);
    const bool useExp2 = (t.useExp2 != 0);
    const bool useGate = (t.useGateInKernel != 0);
    const uint32_t lbBits = static_cast<uint32_t>(t.lowerBoundBits);
    const float lowerBound = *reinterpret_cast<const float *>(&lbBits);
    const bool safeGate = (lowerBound != 0.0f);

    if ASCEND_IS_AIV {
        const uint32_t block = GetBlockIdx() / GetSubBlockNum();
        const uint32_t lane = GetSubBlockIdx();
        const uint32_t colK = lane * halfK;
        const uint32_t colV = lane * halfV;
        const uint32_t nK = (K > colK) ? ((K - colK < halfK) ? (K - colK) : halfK) : 0U;
        const uint32_t nV = (V > colV) ? ((V - colV < halfV) ? (V - colV) : halfV) : 0U;
        const uint32_t alignedKF = (nK + 7U) & ~7U;
        const uint32_t alignedVF = (nV + 7U) & ~7U;
        const uint8_t rightPadKF = static_cast<uint8_t>(alignedKF - nK);
        const uint8_t rightPadVF = static_cast<uint8_t>(alignedVF - nV);
        const uint32_t ubStrideKF = (halfK - alignedKF) / 8U;
        const uint32_t ubStrideVF = (halfV - alignedVF) / 8U;
        const uint32_t alignedKH = (nK + 15U) & ~15U;
        const uint32_t alignedVH = (nV + 15U) & ~15U;
        const uint8_t rightPadKH = static_cast<uint8_t>(alignedKH - nK);
        const uint8_t rightPadVH = static_cast<uint8_t>(alignedVH - nV);
        const uint32_t ubStrideKH = (halfK - alignedKH) / 16U;
        const uint32_t ubStrideVH = (halfV - alignedVH) / 16U;
        GM_ADDR blockWs = workspace + static_cast<uint64_t>(block) * RECOMPUTE_KV256_BLOCK_BYTES;

        TPipe pipe;
        TBuf<TPosition::VECCALC> gkBuf, bufA, bufB, bufC, tmp1, tmp2, rawBuf, out1, out2, metaBuf;
        pipe.InitBuffer(gkBuf, 64 * 64 * 4);   // 16 KiB (max halfK=64)
        pipe.InitBuffer(bufA, 16 * 64 * 4);    // 4 KiB
        pipe.InitBuffer(bufB, 16 * 64 * 4);    // 4 KiB
        pipe.InitBuffer(bufC, 16 * 64 * 4);    // 4 KiB
        pipe.InitBuffer(tmp1, 16 * 64 * 4);    // 4 KiB
        pipe.InitBuffer(tmp2, 16 * 64 * 4);    // 4 KiB
        pipe.InitBuffer(rawBuf, 16 * 64 * 4);  // 4 KiB
        pipe.InitBuffer(out1, 16 * 64 * 4);    // 4 KiB
        pipe.InitBuffer(out2, 16 * 64 * 4);    // 4 KiB
        pipe.InitBuffer(metaBuf, 4096);

        auto gkL = gkBuf.Get<float>();
        auto qL = bufA.Get<float>();
        auto kL = bufB.Get<float>();
        auto vL = bufC.Get<float>();
        auto t1 = tmp1.Get<float>();
        auto t2 = tmp2.Get<float>();
        auto rawF = rawBuf.Get<float>();
        auto o1 = out1.Get<float>();
        auto o2 = out2.Get<float>();
        auto meta = metaBuf.Get<float>();
        auto betaL = meta;             // [0..63]
        auto betaBrcb = meta[64];      // [64..575]
        auto biasL = meta[576];        // [576..639]
        auto lastGL = meta[640];       // [640..703]
        auto accumL = meta[704];       // [704..767]
        auto scL = meta[768];          // [768..783]

        const event_t evMte2V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
        const event_t evVMte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
        const event_t evVMte3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
        const event_t evMte3V = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
        const event_t evMte2Mte3 = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE3>());
        const event_t evMte3Mte2 = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());
        const event_t evVS = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_S>());

        GlobalTensor<float> qGm, kGm, betaGm, aLogGm, biasGm, qgGm, kgGm, gkGm, wGm, uGm;
        GlobalTensor<ValueT> vGm;
        GlobalTensor<GateT> gGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ ValueT *>(v));
        gGm.SetGlobalBuffer(reinterpret_cast<__gm__ GateT *>(g));
        betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
        if (t.hasALog) aLogGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
        if (t.hasDtBias) biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bias));
        qgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(qg));
        kgGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kg));
        gkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gk));
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(w));
        uGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(u));

        uint64_t iter = 0;
        for (uint64_t task = block; task < totalTasks; task += stride, ++iter) {
            const uint64_t chunk = task / static_cast<uint64_t>(t.Hv);
            const uint64_t head = task % static_cast<uint64_t>(t.Hv);
            uint64_t begin = 0, end = 0, batch = 0;
            RecomputeKv256Coords(t, cu, indices, chunk, begin, end, batch);
            const uint32_t rows = (end - begin < 64ULL) ? static_cast<uint32_t>(end - begin) : 64U;
            const uint64_t token = (batch * static_cast<uint64_t>(t.Hv) + head) * static_cast<uint64_t>(t.T) + begin;
            const uint64_t tm = (batch * static_cast<uint64_t>(t.T) + begin) * static_cast<uint64_t>(t.Hv) + head;
            const uint64_t gBase = (gateTm ? tm : token) * static_cast<uint64_t>(K) + colK;
            const uint32_t gRowStride = static_cast<uint32_t>(gateTm ? (t.Hv * K) : K);
            const uint64_t vBase = (valueTm ? tm : token) * static_cast<uint64_t>(V) + colV;
            const uint32_t vRowStride = static_cast<uint32_t>(valueTm ? (t.Hv * V) : V);
            const uint64_t tokBaseK = token * static_cast<uint64_t>(K) + colK;

            Duplicate(betaL, 0.0f, 64);
            if (useGate && t.hasDtBias && nK < halfK) {
                Duplicate(biasL, 0.0f, halfK);
            }
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
            {
                DataCopyExtParams bc{1, rows * 4U, 0, 0, 0};
                DataCopyPadExtParams<float> bp{true, 0, static_cast<uint8_t>(((rows + 7U) & ~7U) - rows), 0.0f};
                DataCopyPad(betaL, betaGm[token], bc, bp);
            }
            float aVal = 1.0f;
            if (useGate && t.hasDtBias) {
                DataCopyExtParams bc{1, nK * 4U, 0, 0, 0};
                DataCopyPadExtParams<float> bp{rightPadKF != 0U, 0, rightPadKF, 0.0f};
                DataCopyPad(biasL, biasGm[head * static_cast<uint64_t>(K) + colK], bc, bp);
            }
            if (useGate && t.hasALog) {
                DataCopyExtParams ac{1, 4U, 0, 0, 0};
                DataCopyPadExtParams<float> ap{true, 0, 7, 0.0f};
                DataCopyPad(scL, aLogGm[head], ac, ap);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            Brcb(betaBrcb, betaL, 8, {1, 8});
            if (useGate && t.hasALog) {
                Exp(scL, scL, 8);
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                aVal = scL.GetValue(0);
            }
            if (useGate) {
                Duplicate(accumL, 0.0f, halfK);
            }
            PipeBarrier<PIPE_V>();

            for (uint32_t r0 = 0; r0 < rows; r0 += 16U) {
                const uint32_t cnt = (rows - r0 < 16U) ? (rows - r0) : 16U;
                const uint32_t elems = cnt * halfK;
                if (nK < halfK) {
                    if constexpr (sizeof(GateT) == 4) {
                        Duplicate(t1, 0.0f, elems);
                    } else {
                        Duplicate(rawF, 0.0f, elems);
                    }
                }
                SetFlag<HardEvent::V_MTE2>(evVMte2);
                WaitFlag<HardEvent::V_MTE2>(evVMte2);
                if constexpr (sizeof(GateT) == 4) {
                    DataCopyExtParams gc{static_cast<uint16_t>(cnt), nK * 4U,
                                         static_cast<uint32_t>((gRowStride - nK) * 4U), ubStrideKF, 0};
                    DataCopyPadExtParams<float> gp{rightPadKF != 0U, 0, rightPadKF, 0.0f};
                    DataCopyPad(t1, gGm[gBase + uint64_t(r0) * gRowStride], gc, gp);
                } else {
                    auto gRaw = rawF.ReinterpretCast<GateT>();
                    DataCopyExtParams gc{static_cast<uint16_t>(cnt), static_cast<uint32_t>(nK * sizeof(GateT)),
                                         static_cast<uint32_t>((gRowStride - nK) * sizeof(GateT)), ubStrideKH, 0};
                    DataCopyPadExtParams<GateT> gp{rightPadKH != 0U, 0, rightPadKH, GateT(0)};
                    DataCopyPad(gRaw, gGm[gBase + uint64_t(r0) * gRowStride], gc, gp);
                }
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);
                if constexpr (sizeof(GateT) != 4) {
                    Cast(t1, rawF.ReinterpretCast<GateT>(), RoundMode::CAST_NONE, elems);
                    PipeBarrier<PIPE_V>();
                }
                if (useGate) {
                    if (t.hasDtBias) {
                        Add(t1, t1, biasL, halfK, static_cast<uint8_t>(cnt), {1, 1, 1, kBlk, kBlk, 0});
                        PipeBarrier<PIPE_V>();
                    }
                    if (safeGate) {
                        Muls(t1, t1, aVal, elems);
                        PipeBarrier<PIPE_V>();
                        Abs(t2, t1, elems);
                        PipeBarrier<PIPE_V>();
                        Muls(t2, t2, -1.0f, elems);
                        PipeBarrier<PIPE_V>();
                        Exp(t2, t2, elems);
                        PipeBarrier<PIPE_V>();
                        Adds(t2, t2, 1.0f, elems);
                        PipeBarrier<PIPE_V>();
                        Mins(t1, t1, 0.0f, elems);
                        PipeBarrier<PIPE_V>();
                        Exp(t1, t1, elems);
                        PipeBarrier<PIPE_V>();
                        Div(t1, t1, t2, elems);
                        PipeBarrier<PIPE_V>();
                        Muls(t1, t1, useExp2 ? (lowerBound * 1.4426950408889634f) : lowerBound, elems);
                        PipeBarrier<PIPE_V>();
                    } else {
                        // softplus(x) = max(x, 0) + log(1 + exp(-abs(x)))
                        Abs(t2, t1, elems);
                        PipeBarrier<PIPE_V>();
                        Muls(t2, t2, -1.0f, elems);
                        PipeBarrier<PIPE_V>();
                        Exp(t2, t2, elems);
                        PipeBarrier<PIPE_V>();
                        Adds(o1, t2, 1.0f, elems);
                        PipeBarrier<PIPE_V>();
                        Ln(o1, o1, elems);
                        PipeBarrier<PIPE_V>();
                        Maxs(t1, t1, 0.0f, elems);
                        PipeBarrier<PIPE_V>();
                        Add(t1, t1, o1, elems);
                        PipeBarrier<PIPE_V>();
                        Muls(t1, t1, useExp2 ? (-aVal * 1.4426950408889634f) : (-aVal), elems);
                        PipeBarrier<PIPE_V>();
                    }
                    for (uint32_t r = 0; r < cnt; ++r) {
                        Add(accumL, accumL, t1[r * halfK], halfK);
                        PipeBarrier<PIPE_V>();
                        Adds(gkL[(r0 + r) * halfK], accumL, 0.0f, halfK);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    Adds(gkL[r0 * halfK], t1, 0.0f, elems);
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);
            {
                DataCopyExtParams wc{static_cast<uint16_t>(rows), nK * 4U, ubStrideKF, (K - nK) * 4U, 0};
                DataCopyPad(gkGm[tokBaseK], gkL, wc);
            }
            Adds(lastGL, gkL[(rows - 1U) * halfK], 0.0f, halfK);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);

            const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
            if (iter >= 2ULL) {
                if (padOut) {
                    CrossCoreWaitFlag<0x2, PIPE_MTE2>(FREE_BASE + slot);
                    FlushSmallCubeSlot(t, cu, indices, blockWs, wGm, uGm, o1, o2,
                                       task - 2ULL * stride, slot, K, V, Kp, Vp,
                                       halfK, halfV, colK, colV, nK, nV,
                                       ubStrideKF, ubStrideVF, padK, padV,
                                       evVMte2, evMte2Mte3, evMte3Mte2, evMte3V);
                } else {
                    CrossCoreWaitFlag<0x2, PIPE_MTE3>(FREE_BASE + slot);
                }
            }
            GlobalTensor<float> wRhsGm, uRhsGm;
            wRhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(blockWs + slot * RECOMPUTE_KV256_SLOT_BYTES));
            uRhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(blockWs + slot * RECOMPUTE_KV256_SLOT_BYTES + 32768ULL));

            const float expScale = useExp2 ? 0.6931471805599453f : 1.0f;
            for (uint32_t r0 = 0; r0 < 64U; r0 += 16U) {
                const uint32_t cnt = (rows > r0) ? ((rows - r0 < 16U) ? (rows - r0) : 16U) : 0U;
                if (cnt == 0U) {
                    Duplicate(o1, 0.0f, 16 * 64);
                    SetFlag<HardEvent::V_MTE3>(evVMte3);
                    WaitFlag<HardEvent::V_MTE3>(evVMte3);
                    DataCopyExtParams zK{16, halfK * 4U, 0, halfK * 4U, 0};
                    DataCopyExtParams zV{16, halfV * 4U, 0, halfV * 4U, 0};
                    DataCopyPad(wRhsGm[r0 * Kp + colK], o1, zK);
                    DataCopyPad(uRhsGm[r0 * Vp + colV], o1, zV);
                    SetFlag<HardEvent::MTE3_V>(evMte3V);
                    WaitFlag<HardEvent::MTE3_V>(evMte3V);
                    continue;
                }
                const uint32_t elemsK = cnt * halfK;
                const uint32_t elemsV = cnt * halfV;
                if (nK < halfK) {
                    Duplicate(qL, 0.0f, elemsK);
                    Duplicate(kL, 0.0f, elemsK);
                }
                if (nV < halfV) {
                    if constexpr (sizeof(ValueT) == 4) {
                        Duplicate(vL, 0.0f, elemsV);
                    } else {
                        Duplicate(rawF, 0.0f, elemsV);
                    }
                }
                SetFlag<HardEvent::V_MTE2>(evVMte2);
                WaitFlag<HardEvent::V_MTE2>(evVMte2);
                {
                    DataCopyExtParams fcp{static_cast<uint16_t>(cnt), nK * 4U, (K - nK) * 4U, ubStrideKF, 0};
                    DataCopyPadExtParams<float> fpad{rightPadKF != 0U, 0, rightPadKF, 0.0f};
                    DataCopyPad(qL, qGm[tokBaseK + uint64_t(r0) * K], fcp, fpad);
                    DataCopyPad(kL, kGm[tokBaseK + uint64_t(r0) * K], fcp, fpad);
                    if constexpr (sizeof(ValueT) == 4) {
                        DataCopyExtParams vcp{static_cast<uint16_t>(cnt), nV * 4U,
                                              static_cast<uint32_t>((vRowStride - nV) * 4U), ubStrideVF, 0};
                        DataCopyPadExtParams<float> vpad{rightPadVF != 0U, 0, rightPadVF, 0.0f};
                        DataCopyPad(vL, vGm[vBase + uint64_t(r0) * vRowStride], vcp, vpad);
                    } else {
                        auto vRaw = rawF.ReinterpretCast<ValueT>();
                        DataCopyExtParams vcp{static_cast<uint16_t>(cnt), static_cast<uint32_t>(nV * sizeof(ValueT)),
                                              static_cast<uint32_t>((vRowStride - nV) * sizeof(ValueT)), ubStrideVH, 0};
                        DataCopyPadExtParams<ValueT> vpad{rightPadVH != 0U, 0, rightPadVH, ValueT(0)};
                        DataCopyPad(vRaw, vGm[vBase + uint64_t(r0) * vRowStride], vcp, vpad);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);
                if constexpr (sizeof(ValueT) != 4) {
                    Cast(vL, rawF.ReinterpretCast<ValueT>(), RoundMode::CAST_NONE, elemsV);
                }

                if (useExp2) {
                    Muls(t1, gkL[r0 * halfK], expScale, elemsK);
                    PipeBarrier<PIPE_V>();
                    Exp(t1, t1, elemsK);
                } else {
                    Exp(t1, gkL[r0 * halfK], elemsK);
                }
                PipeBarrier<PIPE_V>();

                Mul(o1, qL, t1, elemsK);
                Mul(o2, kL, t1, elemsK);
                PipeBarrier<PIPE_V>();
                Mul(o2, o2, betaBrcb[r0 * 8U], halfK, static_cast<uint8_t>(cnt), {1, 1, 0, kBlk, kBlk, 1});
                if (cnt < 16U) {
                    PipeBarrier<PIPE_V>();
                    Duplicate(o2[elemsK], 0.0f, (16U - cnt) * halfK);
                }
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                {
                    DataCopyExtParams wc{static_cast<uint16_t>(cnt), nK * 4U, ubStrideKF, (K - nK) * 4U, 0};
                    DataCopyExtParams wsCp{16, halfK * 4U, 0, halfK * 4U, 0};
                    DataCopyPad(qgGm[tokBaseK + uint64_t(r0) * K], o1, wc);
                    DataCopyPad(wRhsGm[r0 * Kp + colK], o2, wsCp);
                }
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);

                Sub(t2, lastGL, gkL[r0 * halfK], halfK, static_cast<uint8_t>(cnt), {1, 1, 1, kBlk, 0, kBlk});
                PipeBarrier<PIPE_V>();
                if (useExp2) {
                    Muls(t2, t2, expScale, elemsK);
                    PipeBarrier<PIPE_V>();
                }
                Exp(t2, t2, elemsK);
                PipeBarrier<PIPE_V>();
                Mul(o1, kL, t2, elemsK);
                Mul(o2, vL, betaBrcb[r0 * 8U], halfV, static_cast<uint8_t>(cnt), {1, 1, 0, vBlk, vBlk, 1});
                if (cnt < 16U) {
                    PipeBarrier<PIPE_V>();
                    Duplicate(o2[elemsV], 0.0f, (16U - cnt) * halfV);
                }
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                {
                    DataCopyExtParams wc{static_cast<uint16_t>(cnt), nK * 4U, ubStrideKF, (K - nK) * 4U, 0};
                    DataCopyExtParams wsCp{16, halfV * 4U, 0, halfV * 4U, 0};
                    DataCopyPad(kgGm[tokBaseK + uint64_t(r0) * K], o1, wc);
                    DataCopyPad(uRhsGm[r0 * Vp + colV], o2, wsCp);
                }
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);
                SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(READY_BASE + slot);
        }

        for (uint64_t i = (iter > 2ULL ? iter - 2ULL : 0ULL); i < iter; ++i) {
            const uint32_t s = static_cast<uint32_t>(i & 1ULL);
            if (padOut) {
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(FREE_BASE + s);
                FlushSmallCubeSlot(t, cu, indices, blockWs, wGm, uGm, o1, o2,
                                   block + i * stride, s, K, V, Kp, Vp,
                                   halfK, halfV, colK, colV, nK, nV,
                                   ubStrideKF, ubStrideVF, padK, padV,
                                   evVMte2, evMte2Mte3, evMte3Mte2, evMte3V);
            } else {
                CrossCoreWaitFlag<0x2, PIPE_MTE3>(FREE_BASE + s);
            }
        }
        pipe.ReleaseEventID<HardEvent::MTE2_V>(evMte2V);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(evVMte2);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(evVMte3);
        pipe.ReleaseEventID<HardEvent::MTE3_V>(evMte3V);
        pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(evMte2Mte3);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(evMte3Mte2);
        pipe.ReleaseEventID<HardEvent::V_S>(evVS);
    }

    if ASCEND_IS_AIC {
        const uint32_t block = GetBlockIdx();
        GM_ADDR blockWs = workspace + static_cast<uint64_t>(block) * RECOMPUTE_KV256_BLOCK_BYTES;
        Pipeline64::FastCube cube;
        cube.Init();

        uint64_t iter = 0;
        for (uint64_t task = block; task < totalTasks; task += stride, ++iter) {
            const uint64_t chunk = task / static_cast<uint64_t>(t.Hv);
            const uint64_t head = task % static_cast<uint64_t>(t.Hv);
            uint64_t begin = 0, end = 0, batch = 0;
            RecomputeKv256Coords(t, cu, indices, chunk, begin, end, batch);
            const uint32_t rows = (end - begin < 64ULL) ? static_cast<uint32_t>(end - begin) : 64U;
            const uint64_t token = (batch * static_cast<uint64_t>(t.Hv) + head) * static_cast<uint64_t>(t.T) + begin;
            const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
            const uint64_t wRhsAddr = reinterpret_cast<uint64_t>(blockWs) + slot * RECOMPUTE_KV256_SLOT_BYTES;
            const uint64_t uRhsAddr = wRhsAddr + 32768ULL;
            const uint64_t wTmpAddr = wRhsAddr + 65536ULL;
            const uint64_t uTmpAddr = wRhsAddr + 98304ULL;
            const uint64_t aAddr = reinterpret_cast<uint64_t>(a) + token * 64ULL * 4ULL;
            const uint64_t wOutAddr = padK ? wTmpAddr : (reinterpret_cast<uint64_t>(w) + token * static_cast<uint64_t>(K) * 4ULL);
            const uint64_t uOutAddr = padV ? uTmpAddr : (reinterpret_cast<uint64_t>(u) + token * static_cast<uint64_t>(V) * 4ULL);

            CrossCoreWaitFlag<0x2, PIPE_MTE2>(READY_BASE + slot);
            cube.BeginRes();
            cube.LoadRes(0, aAddr, rows, 64, 64, 64, 64, true);
            cube.ReadyRes();

            cube.Gemm(0, 0, false, true, 0, 0,
                      wRhsAddr, Kp, false, true, 0, 0,
                      wOutAddr, Kp, true,
                      64, Kp, 64, rows, Kp, 64);
            cube.Gemm(0, 0, false, true, 0, 0,
                      uRhsAddr, Vp, false, true, 0, 0,
                      uOutAddr, Vp, true,
                      64, Vp, 64, rows, Vp, 64);
            cube.EndRes();
            if (padOut) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(FREE_BASE + slot);
            } else {
                CrossCoreSetFlag<0x2, PIPE_MTE2>(FREE_BASE + slot);
            }
        }
        cube.End();
    }
}

} // namespace KDA::Arch22
