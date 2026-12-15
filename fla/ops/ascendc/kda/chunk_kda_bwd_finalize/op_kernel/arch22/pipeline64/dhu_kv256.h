// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "fast_cube_kv256.h"
#include "dhu_work.h"

namespace KDA::Arch22::Pipeline64 {

// High-performance K=V=256, C=64 Dhu engine for arch2201:
// - Dynamic BV in {32, 64, 128} so H=96/64 reuse qg/kg/w 2x (BV=128) and H=2 fills 16 AICs (BV=32).
// - Permanent UB state dh split across 2 AIV lanes (laneWidth = BV/2 in {16, 32, 64}).
// - Single write of dh to global x.dh with L2 caching ON (no duplicate workspace dh copy).
// - Full AIC/AIV overlap: Prod1 (qg^T @ dO) overlaps dv_scan add; 4x64-row Prod2 (w^T @ dv_scan)
//   overlaps AIV decay + state update + next dh write.
template <class GradT>
__aicore__ inline void DhuKv256PublishDo(
    AscendC::GlobalTensor<GradT> &doGm, AscendC::GlobalTensor<float> &wsDoGm,
    AscendC::LocalTensor<float> t1, AscendC::LocalTensor<float> rawF,
    uint32_t gradStride, uint32_t colStart, uint32_t laneOff, uint32_t bv, uint32_t laneW,
    event_t evVMte2, event_t evMte2V, event_t evVMte3, event_t evMte3V,
    uint32_t begin, uint32_t rows) {
    using namespace AscendC;
    if (rows < 64U) {
        Duplicate(t1, 0.0f, 64U * laneW);
    }
    SetFlag<HardEvent::V_MTE2>(evVMte2);
    WaitFlag<HardEvent::V_MTE2>(evVMte2);
    if constexpr (sizeof(GradT) == 4) {
        DataCopyExtParams cp{static_cast<uint16_t>(rows), laneW * 4U,
                             (gradStride - laneW) * 4U, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(t1, doGm[uint64_t(begin) * gradStride + colStart], cp, pad);
    } else {
        auto raw = rawF.ReinterpretCast<GradT>();
        DataCopyExtParams cp{static_cast<uint16_t>(rows), static_cast<uint32_t>(laneW * sizeof(GradT)),
                             static_cast<uint32_t>((gradStride - laneW) * sizeof(GradT)), 0, 0};
        DataCopyPadExtParams<GradT> pad{false, 0, 0, GradT(0)};
        DataCopyPad(raw, doGm[uint64_t(begin) * gradStride + colStart], cp, pad);
    }
    SetFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE2_V>(evMte2V);
    if constexpr (sizeof(GradT) != 4) {
        Cast(t1, rawF.ReinterpretCast<GradT>(), RoundMode::CAST_NONE, rows * laneW);
    }
    SetFlag<HardEvent::V_MTE3>(evVMte3);
    WaitFlag<HardEvent::V_MTE3>(evVMte3);
    DataCopyExtParams wr{64, laneW * 4U, 0, (bv - laneW) * 4U, 0};
    DataCopyPad(wsDoGm[laneOff], t1, wr);
    SetFlag<HardEvent::MTE3_V>(evMte3V);
    WaitFlag<HardEvent::MTE3_V>(evMte3V);
}

template <class GradT>
__aicore__ inline void RunDhuKv256(GM_ADDR workspace, const Layout &l, const DhuSequence &x,
                                   AscendC::TPipe *pipePtr, FastCube *cubePtr,
                                   AscendC::LocalTensor<float> stateL,
                                   AscendC::LocalTensor<float> t1, AscendC::LocalTensor<float> t2,
                                   AscendC::LocalTensor<float> rawF, AscendC::LocalTensor<float> decayL,
                                   AscendC::LocalTensor<float> brcbL,
                                   event_t evMte2V, event_t evVMte2, event_t evVMte3,
                                   event_t evMte3V, event_t evMte3Mte2) {
    using namespace AscendC;
    const uint32_t chunks = (x.tokens + 63U) / 64U;
    const uint32_t bv = x.valueCount; // 32, 64, or 128 (always multiple of 32)
    const uint32_t laneW = bv / 2U;   // 16, 32, or 64 floats per lane
    const uint32_t repStride = laneW / 8U; // 2, 4, or 8 blocks of 32B per row

    // L2-resident per-core workspace layout (total 320 KiB <= groupBytes):
    // [0, 32 KiB)     : wsDo     [64, bv] FP32 (stride = bv)
    // [32, 64 KiB)    : wsDuPart [64, bv] FP32 (stride = bv)
    // [64, 192 KiB)   : wsDw     [256, bv] FP32 (stride = bv)
    // [192, 320 KiB)  : wsDrk    [256, bv] FP32 (stride = bv)
    const uint64_t wsBase = reinterpret_cast<uint64_t>(workspace);
    const uint64_t wsDoAddr = wsBase;
    const uint64_t wsDuPartAddr = wsBase + 32ULL * 1024ULL;
    const uint64_t wsDwAddr = wsBase + 64ULL * 1024ULL;
    const uint64_t wsDrkAddr = wsBase + 192ULL * 1024ULL;

    constexpr uint16_t DH_READY = 0;
    constexpr uint16_t DU_PART_READY = 1;
    constexpr uint16_t DU_READY = 2;
    constexpr uint16_t DW_READY = 3;
    constexpr uint16_t DRK_READY_BASE = 4; // 4, 5, 6, 7

    if (chunks == 0U) {
        if ASCEND_IS_AIV {
            if (x.dh0 != 0ULL) {
                const uint32_t lane = GetSubBlockIdx();
                const uint32_t colStart = x.valueStart + lane * laneW;
                if (x.dht != 0ULL) {
                    GlobalTensor<float> dhtGm;
                    dhtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.dht));
                    DataCopyExtParams rd{256, laneW * 4U, (256U - laneW) * 4U, 0, 0};
                    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                    DataCopyPad(stateL, dhtGm[colStart], rd, pad);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                } else {
                    Duplicate(stateL, 0.0f, 256U * laneW);
                    SetFlag<HardEvent::V_MTE3>(evVMte3);
                    WaitFlag<HardEvent::V_MTE3>(evVMte3);
                }
                GlobalTensor<float> dh0Gm;
                dh0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.dh0));
                DataCopyExtParams wr{256, laneW * 4U, 0, (256U - laneW) * 4U, 0};
                DataCopyPad(dh0Gm[colStart], stateL, wr);
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);
                SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
            }
        }
        return;
    }

    if ASCEND_IS_AIV {
        (void)pipePtr;
        const uint32_t lane = GetSubBlockIdx();
        const uint32_t laneOff = lane * laneW;
        const uint32_t colStart = x.valueStart + laneOff;

        GlobalTensor<float> gGm, dvLocalGm, dvOutGm, wsDoGm, wsDuPartGm, wsDwGm, wsDrkGm;
        GlobalTensor<GradT> doGm;
        gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.g.address));
        doGm.SetGlobalBuffer(reinterpret_cast<__gm__ GradT *>(x.grad.address));
        dvLocalGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.local.address));
        dvOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.du.address));
        wsDoGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsDoAddr));
        wsDuPartGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsDuPartAddr));
        wsDwGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsDwAddr));
        wsDrkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsDrkAddr));

        // Initialize state from x.dht or 0.0f, write initial snapshot x.dh[chunks-1], publish first dO
        if (x.dht != 0ULL) {
            GlobalTensor<float> dhtGm;
            dhtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.dht));
            DataCopyExtParams rd{256, laneW * 4U, (256U - laneW) * 4U, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            DataCopyPad(stateL, dhtGm[colStart], rd, pad);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
        } else {
            Duplicate(stateL, 0.0f, 256U * laneW);
            PipeBarrier<PIPE_V>();
        }
        {
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);
            GlobalTensor<float> dhGm;
            dhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.dh + uint64_t(chunks - 1U) * x.snapshotStride));
            DataCopyExtParams wr{256, laneW * 4U, 0, (256U - laneW) * 4U, 0};
            DataCopyPad(dhGm[colStart], stateL, wr);
            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);
        }
        {
            const uint32_t begin0 = (chunks - 1U) * 64U;
            const uint32_t rows0 = (x.tokens - begin0 < 64U) ? (x.tokens - begin0) : 64U;
            DhuKv256PublishDo<GradT>(doGm, wsDoGm, t1, rawF, x.grad.rowStride, colStart, laneOff, bv, laneW,
                                     evVMte2, evMte2V, evVMte3, evMte3V, begin0, rows0);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(DH_READY);

        for (uint32_t c = chunks; c > 0U; --c) {
            const uint32_t ci = c - 1U;
            const uint32_t begin = ci * 64U;
            const uint32_t rows = (x.tokens - begin < 64U) ? (x.tokens - begin) : 64U;
            const uint32_t last = begin + rows - 1U;

            // While AIC computes kg @ dh[ci], preload decay[last] + dv_local[ci]
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
            {
                DataCopyExtParams gc{1, 256U * 4U, 0, 0, 0};
                DataCopyPadExtParams<float> gp{false, 0, 0, 0.0f};
                DataCopyPad(decayL, gGm[uint64_t(last) * 256ULL], gc, gp);
                DataCopyExtParams lc{static_cast<uint16_t>(rows), laneW * 4U, (256U - laneW) * 4U, 0, 0};
                DataCopyPad(t2, dvLocalGm[uint64_t(begin) * 256ULL + colStart], lc, gp);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            if (x.exp2) {
                Muls(decayL, decayL, 0.6931471805599453f, 256);
                PipeBarrier<PIPE_V>();
            }
            Exp(decayL, decayL, 256);
            PipeBarrier<PIPE_V>();
            Brcb(brcbL, decayL, 32, {1, 8});
            PipeBarrier<PIPE_V>();

            // Wait for kg @ dh[ci] -> wsDuPart, add dv_local, write dv_scan[ci]
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(DU_PART_READY);
            {
                DataCopyExtParams cp{static_cast<uint16_t>(rows), laneW * 4U, (bv - laneW) * 4U, 0, 0};
                DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                DataCopyPad(t1, wsDuPartGm[laneOff], cp, pad);
            }
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            Add(t1, t1, t2, rows * laneW);
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);
            {
                DataCopyExtParams wr{static_cast<uint16_t>(rows), laneW * 4U, 0, (256U - laneW) * 4U, 0};
                DataCopyPad(dvOutGm[uint64_t(begin) * 256ULL + colStart], t1, wr);
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);
            SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(DU_READY);

            // Wait for qg^T @ dO -> wsDw (computed while AIV added dv_scan)
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(DW_READY);

            // 4 x 64-row overlapped state update & next-dh write
            GlobalTensor<float> nextDhGm;
            const bool writeNextDh = (ci > 0U);
            const bool writeDh0 = (ci == 0U && x.dh0 != 0ULL);
            if (writeNextDh) {
                nextDhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.dh + uint64_t(ci - 1U) * x.snapshotStride));
            } else if (writeDh0) {
                nextDhGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.dh0));
            }

            for (uint32_t blk = 0U; blk < 4U; ++blk) {
                const uint32_t row0 = blk * 64U;
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(DRK_READY_BASE + blk);
                {
                    DataCopyExtParams cp{64, laneW * 4U, (bv - laneW) * 4U, 0, 0};
                    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                    DataCopyPad(t1, wsDwGm[row0 * bv + laneOff], cp, pad);
                    DataCopyPad(t2, wsDrkGm[row0 * bv + laneOff], cp, pad);
                }
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);
                auto stBlk = stateL[row0 * laneW];
                // state = state * exp(g_last) + scale * dw - drk
                Muls(t1, t1, x.scale, 64U * laneW);
                Mul(stBlk, stBlk, brcbL[row0 * 8U], static_cast<uint64_t>(laneW), 64,
                    {1, 1, 0, static_cast<uint8_t>(repStride), static_cast<uint8_t>(repStride), 1});
                PipeBarrier<PIPE_V>();
                Add(stBlk, stBlk, t1, 64U * laneW);
                PipeBarrier<PIPE_V>();
                Sub(stBlk, stBlk, t2, 64U * laneW);
                if (writeNextDh || writeDh0) {
                    SetFlag<HardEvent::V_MTE3>(evVMte3);
                    WaitFlag<HardEvent::V_MTE3>(evVMte3);
                    DataCopyExtParams wr{64, laneW * 4U, 0, (256U - laneW) * 4U, 0};
                    DataCopyPad(nextDhGm[uint64_t(row0) * 256ULL + colStart], stBlk, wr);
                    SetFlag<HardEvent::MTE3_V>(evMte3V);
                    WaitFlag<HardEvent::MTE3_V>(evMte3V);
                    SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                    WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                } else {
                    SetFlag<HardEvent::V_MTE2>(evVMte2);
                    WaitFlag<HardEvent::V_MTE2>(evVMte2);
                }
            }

            // Prepare next chunk's dO into wsDo and release AIC for next chunk
            if (ci > 0U) {
                const uint32_t nextBegin = (ci - 1U) * 64U;
                const uint32_t nextRows = (x.tokens - nextBegin < 64U) ? (x.tokens - nextBegin) : 64U;
                DhuKv256PublishDo<GradT>(doGm, wsDoGm, t1, rawF, x.grad.rowStride, colStart, laneOff, bv, laneW,
                                         evVMte2, evMte2V, evVMte3, evMte3V, nextBegin, nextRows);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(DH_READY);
            }
        }
    }

    if ASCEND_IS_AIC {
        FastCube &cube = *cubePtr;

        for (uint32_t c = chunks; c > 0U; --c) {
            const uint32_t ci = c - 1U;
            const uint32_t begin = ci * 64U;
            const uint32_t rows = (x.tokens - begin < 64U) ? (x.tokens - begin) : 64U;
            const uint64_t kgAddr = x.kg.address + uint64_t(begin) * 256ULL * 4ULL;
            const uint64_t qgAddr = x.qg.address + uint64_t(begin) * 256ULL * 4ULL;
            const uint64_t wAddr = x.w.address + uint64_t(begin) * 256ULL * 4ULL;
            const uint64_t dhAddr = x.dh + uint64_t(ci) * x.snapshotStride + uint64_t(x.valueStart) * 4ULL;
            const uint64_t duAddr = x.du.address + (uint64_t(begin) * 256ULL + x.valueStart) * 4ULL;

            CrossCoreWaitFlag<0x2, PIPE_MTE2>(DH_READY);

            // 1. wsDuPart[64, bv] = kg[rows, 256] @ dh[256, bv] (dh hits L2 cache!)
            cube.Gemm(kgAddr, 256, false, true, 0, 0,
                      dhAddr, 256, false, true, 0, 0,
                      wsDuPartAddr, bv, true,
                      64, bv, 256, rows, bv, 256);
            CrossCoreSetFlag<0x2, PIPE_FIX>(DU_PART_READY);

            // 2. wsDw[256, bv] = qg^T[256, rows] @ wsDo[64, bv] (overlapped with AIV dv_scan add!)
            // Pin wsDo[64, bv] (<= 32 KiB) in resident L1 across all 4 (64 x bv x 64) blocks
            cube.BeginRes();
            cube.LoadRes(0, wsDoAddr, 64, bv, 64, bv, bv, true);
            cube.ReadyRes();
            if (bv <= 64U) {
                // 2 blocks of 128 x bv x 64
                for (uint32_t k0 = 0U; k0 < 256U; k0 += 128U) {
                    cube.Gemm(qgAddr + uint64_t(k0) * 4ULL, 256, true, true, 0, 0,
                              0, 0, false, true, 0, 0,
                              wsDwAddr + uint64_t(k0) * bv * 4ULL, bv, true,
                              128, bv, 64, 128, bv, rows);
                }
            } else {
                // bv == 128: 4 blocks of 64 x 128 x 64
                for (uint32_t k0 = 0U; k0 < 256U; k0 += 64U) {
                    cube.Gemm(qgAddr + uint64_t(k0) * 4ULL, 256, true, true, 0, 0,
                              0, 0, false, true, 0, 0,
                              wsDwAddr + uint64_t(k0) * bv * 4ULL, bv, true,
                              64, bv, 64, 64, bv, rows);
                }
            }
            cube.EndRes();
            CrossCoreSetFlag<0x2, PIPE_FIX>(DW_READY);

            // 3. Wait for dv_scan[ci], pin dv_scan[64, bv] in L1, compute wsDrk in 4 x 64-row blocks
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(DU_READY);
            cube.BeginRes();
            cube.LoadRes(0, duAddr, rows, bv, 64, bv, 256, true);
            cube.ReadyRes();
            for (uint32_t blk = 0U; blk < 4U; ++blk) {
                const uint32_t k0 = blk * 64U;
                cube.Gemm(wAddr + uint64_t(k0) * 4ULL, 256, true, true, 0, 0,
                          0, 0, false, true, 0, 0,
                          wsDrkAddr + uint64_t(k0) * bv * 4ULL, bv, true,
                          64, bv, 64, 64, bv, rows);
                CrossCoreSetFlag<0x2, PIPE_FIX>(DRK_READY_BASE + blk);
            }
            cube.EndRes();
        }
    }
}

} // namespace KDA::Arch22::Pipeline64
