// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"

namespace KDA::Arch22::Pipeline64 {

// High-throughput asynchronous double-buffered Cube engine for K=V=256, C=64 on arch2201.
// Supports 64x64, 64x128, 128x64 tiles with kStep=64, 256 KiB resident L1 buffer,
// per-operand L2 cache hints, and strict FP32 cube precision (HF32 disabled).
class FastCube {
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::A1> l1_;   // 128 KiB: 2 slots x (32 KiB A + 32 KiB B)
    AscendC::TBuf<AscendC::TPosition::A1> res_;  // 256 KiB: resident L1 operands
    AscendC::TBuf<AscendC::TPosition::A2> l0a_;  // 64 KiB: 2 slots x 32 KiB
    AscendC::TBuf<AscendC::TPosition::B2> l0b_;  // 64 KiB: 2 slots x 32 KiB
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_; // 128 KiB: 2 slots x 64 KiB
    event_t l1Free_[2]{}, l1Ready_[2]{};
    event_t abFree_[2]{}, abReady_[2]{};
    event_t cFree_[2]{}, cReady_[2]{};
    event_t resFree_{}, resReady_{};
    uint32_t pkt_ = 0;
    uint32_t out_ = 0;

    static constexpr uint32_t L1_SLOT_FLOATS = 16384; // 64 KiB
    static constexpr uint32_t L1_HALF_FLOATS = 8192;  // 32 KiB
    static constexpr uint32_t L0_SLOT_FLOATS = 8192;  // 32 KiB
    static constexpr uint32_t L0C_SLOT_FLOATS = 16384; // 64 KiB

    __aicore__ inline void CopyNd2Nz(AscendC::LocalTensor<float> dst, uint64_t addr,
                                     uint32_t validR, uint32_t validC,
                                     uint32_t padR, uint32_t padC,
                                     uint32_t srcStride, bool cacheL2) {
        using namespace AscendC;
        if (validR < padR || validC < padC) {
            InitConstValueParams<float> z(1, static_cast<uint16_t>((padR * padC) / 8), 0, 0.0f);
            InitConstValue(dst, z);
            PipeBarrier<PIPE_MTE2>();
        }
        if (validR == 0 || validC == 0) {
            return;
        }
        GlobalTensor<float> src;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(addr));
        if (!cacheL2) {
            src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.nValue = validR;
        cp.dValue = validC;
        cp.srcDValue = srcStride;
        cp.dstNzC0Stride = padR;
        cp.dstNzNStride = 1;
        DataCopy(dst, src, cp);
    }

    __aicore__ inline void LoadA2(AscendC::LocalTensor<float> a2, AscendC::LocalTensor<float> a1,
                                  uint32_t m, uint32_t kr, bool ta) {
        using namespace AscendC;
        if (ta) {
            LoadData3DParamsV2<float> tr{};
            tr.l1H = 1;
            tr.l1W = kr;
            tr.strideW = tr.strideH = tr.filterW = tr.filterH = 1;
            tr.dilationFilterW = tr.dilationFilterH = 1;
            tr.enTranspose = true;
            tr.mExtension = kr;
            tr.channelSize = m;
            tr.kExtension = m;
            LoadData(a2, a1, tr);
        } else {
            LoadData2DParams ld{};
            ld.repeatTimes = static_cast<uint8_t>(kr / 8);
            ld.srcStride = static_cast<uint16_t>(m / 16);
            for (uint32_t r = 0; r < m / 16; ++r) {
                LoadData(a2[r * kr * 16], a1[r * 128], ld);
            }
        }
    }

    __aicore__ inline void LoadB2(AscendC::LocalTensor<float> b2, AscendC::LocalTensor<float> b1,
                                  uint32_t kr, uint32_t n, bool tb) {
        using namespace AscendC;
        if (tb) {
            LoadData2DParams ld{};
            ld.repeatTimes = static_cast<uint8_t>((kr * n) / 128);
            ld.srcStride = 1;
            LoadData(b2, b1, ld);
        } else {
            LoadData3DParamsV2<float> tr{};
            tr.l1H = 1;
            tr.l1W = kr;
            tr.strideW = tr.strideH = tr.filterW = tr.filterH = 1;
            tr.dilationFilterW = tr.dilationFilterH = 1;
            tr.enTranspose = true;
            tr.mExtension = kr;
            tr.channelSize = n;
            tr.kExtension = n;
            LoadData(b2, b1, tr);
        }
    }

    __aicore__ inline void PrefetchStep(uint32_t slot,
                                        uint64_t aAddr, uint32_t aStride, bool ta, bool cacheA, bool hasA,
                                        uint64_t bAddr, uint32_t bStride, bool tb, bool cacheB, bool hasB,
                                        uint32_t m, uint32_t n, uint32_t validM, uint32_t validN,
                                        uint32_t begin, uint32_t kr, uint32_t validK) {
        using namespace AscendC;
        if (!hasA && !hasB) {
            return;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
        auto a1 = l1_.Get<float>()[slot * L1_SLOT_FLOATS];
        auto b1 = a1[L1_HALF_FLOATS];
        if (hasA) {
            const uint64_t off = ta ? (uint64_t(begin) * aStride) : uint64_t(begin);
            CopyNd2Nz(a1, aAddr + off * 4ULL,
                      ta ? validK : validM, ta ? validM : validK,
                      ta ? kr : m, ta ? m : kr,
                      aStride, cacheA);
        }
        if (hasB) {
            const uint64_t off = tb ? uint64_t(begin) : (uint64_t(begin) * bStride);
            CopyNd2Nz(b1, bAddr + off * 4ULL,
                      tb ? validN : validK, tb ? validK : validN,
                      tb ? n : kr, tb ? kr : n,
                      bStride, cacheB);
        }
        SetFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
    }

public:
    __aicore__ inline void Init() {
        using namespace AscendC;
        pipe_.InitBuffer(l1_, 128 * 1024);
        pipe_.InitBuffer(res_, 256 * 1024);
        pipe_.InitBuffer(l0a_, 64 * 1024);
        pipe_.InitBuffer(l0b_, 64 * 1024);
        pipe_.InitBuffer(l0c_, 128 * 1024);
        SetHF32Mode(false);
        for (uint32_t i = 0; i < 2; ++i) {
            l1Free_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
            l1Ready_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
            abFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
            abReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
            cFree_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
            cReady_[i] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
            SetFlag<HardEvent::FIX_M>(cFree_[i]);
        }
        resFree_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
        resReady_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
        SetFlag<HardEvent::MTE1_MTE2>(resFree_);
        pkt_ = 0;
        out_ = 0;
    }

    __aicore__ inline AscendC::LocalTensor<float> Res(uint32_t floatOffset = 0) {
        return res_.Get<float>()[floatOffset];
    }

    __aicore__ inline void BeginRes() {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(resFree_);
    }

    __aicore__ inline void LoadRes(uint32_t floatOffset, uint64_t addr,
                                   uint32_t validR, uint32_t validC,
                                   uint32_t padR, uint32_t padC,
                                   uint32_t srcStride, bool cacheL2 = true) {
        CopyNd2Nz(res_.Get<float>()[floatOffset], addr, validR, validC, padR, padC, srcStride, cacheL2);
    }

    __aicore__ inline void ReadyRes() {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(resReady_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(resReady_);
    }

    __aicore__ inline void EndRes() {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(resFree_);
    }

    // Full double-buffered GEMM: C[m, n] = A[m, k] * B[k, n] (with optional ta, tb).
    // m, n multiples of 16; k multiple of 64 (or <= 64 padded to 64).
    // If aAddr == 0, A is read from res_[aResOff + (begin/64)*aResStep].
    // If bAddr == 0, B is read from res_[bResOff + (begin/64)*bResStep].
    __aicore__ inline void Gemm(uint64_t aAddr, uint32_t aStride, bool ta, bool cacheA,
                                uint32_t aResOff, uint32_t aResStep,
                                uint64_t bAddr, uint32_t bStride, bool tb, bool cacheB,
                                uint32_t bResOff, uint32_t bResStep,
                                uint64_t dstAddr, uint32_t dstStride, bool cacheOut,
                                uint32_t m, uint32_t n, uint32_t k,
                                uint32_t validM, uint32_t validN, uint32_t validK,
                                bool accumulate = false, bool publish = true) {
        using namespace AscendC;
        constexpr uint32_t KSTEP = 64;
        const bool hasA = (aAddr != 0);
        const bool hasB = (bAddr != 0);
        const uint32_t cs = out_ & 1U;
        auto c = l0c_.Get<float>()[cs * L0C_SLOT_FLOATS];

        const uint32_t k0 = (k < KSTEP) ? k : KSTEP;
        const uint32_t vk0 = (validK < k0) ? validK : k0;
        PrefetchStep(pkt_ & 1U, aAddr, aStride, ta, cacheA, hasA,
                     bAddr, bStride, tb, cacheB, hasB,
                     m, n, validM, validN, 0, k0, vk0);

        for (uint32_t begin = 0; begin < k; begin += KSTEP, ++pkt_) {
            const uint32_t slot = pkt_ & 1U;
            const uint32_t kr = (k - begin < KSTEP) ? (k - begin) : KSTEP;
            if (begin + KSTEP < k) {
                const uint32_t nextKr = (k - (begin + KSTEP) < KSTEP) ? (k - (begin + KSTEP)) : KSTEP;
                const uint32_t nextVk = validK > (begin + KSTEP)
                    ? ((validK - (begin + KSTEP) < nextKr) ? (validK - (begin + KSTEP)) : nextKr)
                    : 0;
                PrefetchStep((pkt_ + 1U) & 1U, aAddr, aStride, ta, cacheA, hasA,
                             bAddr, bStride, tb, cacheB, hasB,
                             m, n, validM, validN, begin + KSTEP, nextKr, nextVk);
            }
            if (hasA || hasB) {
                WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
            }
            WaitFlag<HardEvent::M_MTE1>(abFree_[slot]);
            auto a1 = hasA ? l1_.Get<float>()[slot * L1_SLOT_FLOATS]
                           : res_.Get<float>()[aResOff + (begin / KSTEP) * aResStep];
            auto b1 = hasB ? l1_.Get<float>()[slot * L1_SLOT_FLOATS + L1_HALF_FLOATS]
                           : res_.Get<float>()[bResOff + (begin / KSTEP) * bResStep];
            auto a2 = l0a_.Get<float>()[slot * L0_SLOT_FLOATS];
            auto b2 = l0b_.Get<float>()[slot * L0_SLOT_FLOATS];
            LoadA2(a2, a1, m, kr, ta);
            LoadB2(b2, b1, kr, n, tb);
            if (hasA || hasB) {
                SetFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
            }
            SetFlag<HardEvent::MTE1_M>(abReady_[slot]);
            WaitFlag<HardEvent::MTE1_M>(abReady_[slot]);
            if (begin == 0 && !accumulate) {
                WaitFlag<HardEvent::FIX_M>(cFree_[cs]);
            }
            MmadParams mm{};
            mm.m = m;
            mm.n = n;
            mm.k = kr;
            mm.cmatrixInitVal = (begin == 0 && !accumulate);
            mm.kDirectionAlign = ta;
            if (!mm.cmatrixInitVal) PipeBarrier<PIPE_M>();
            Mmad(c, a2, b2, mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[slot]);
        }

        if (!publish) {
            return;
        }
        SetFlag<HardEvent::M_FIX>(cReady_[cs]);
        WaitFlag<HardEvent::M_FIX>(cReady_[cs]);
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dstAddr));
        if (!cacheOut) {
            dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        auto fp = FixpipeParamsV220(n, validM, m, dstStride, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(dst, c, fp);
        SetFlag<HardEvent::FIX_M>(cFree_[cs]);
        ++out_;
    }

    __aicore__ inline void DrainFixToMte2() {
        using namespace AscendC;
        const event_t id = static_cast<event_t>(pipe_.FetchEventID(HardEvent::FIX_MTE2));
        SetFlag<HardEvent::FIX_MTE2>(id);
        WaitFlag<HardEvent::FIX_MTE2>(id);
    }

    __aicore__ inline void End() {
        using namespace AscendC;
        WaitFlag<HardEvent::MTE1_MTE2>(resFree_);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(resFree_);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(resReady_);
        for (uint32_t i = 0; i < 2; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[i]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);
            WaitFlag<HardEvent::FIX_M>(cFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(l1Free_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(l1Ready_[i]);
            pipe_.ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
            pipe_.ReleaseEventID<HardEvent::MTE1_M>(abReady_[i]);
            pipe_.ReleaseEventID<HardEvent::FIX_M>(cFree_[i]);
            pipe_.ReleaseEventID<HardEvent::M_FIX>(cReady_[i]);
        }
    }
};

} // namespace KDA::Arch22::Pipeline64
