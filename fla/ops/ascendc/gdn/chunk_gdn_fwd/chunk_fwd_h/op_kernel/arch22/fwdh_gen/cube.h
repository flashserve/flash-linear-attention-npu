// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Generalized P32 Cube work body (W1): compile-time Q=Kp(=K for aligned W1), N tile width.
// Same pipeline as the validated fwdh256/cube.h: two L1/L0AB packets, full K reduction
// retained in one L0C bank, right operand resident in L1, per-bank ready/free tokens.
// Differences: B block and MMAD/Fixpipe N are parameterized; GM row strides are runtime.
#include "kernel_operator.h"

namespace GDN::Arch22::FwdHGen {

constexpr uint32_t PACKET_K = 64;      // K per packet, fixed
constexpr uint32_t PACKET_ROWS = 64;   // M rows per packet slot capacity

template <int Q, int N>
class Cube {
    // L1 slot floats: A 4096 + B 64*N; two slots.
    static constexpr uint32_t L1_SLOT_FLOATS = 4096 + 64 * N;
    static constexpr uint32_t L0B_FLOATS = 64 * N;   // one B bank
    static constexpr uint32_t L0C_FLOATS = 64 * N;   // one C bank
    AscendC::TPipe &pipe_;
    AscendC::TBuf<AscendC::TPosition::A1> l1_;
    AscendC::TBuf<AscendC::TPosition::A2> a_;
    AscendC::TBuf<AscendC::TPosition::B2> b_;
    AscendC::TBuf<AscendC::TPosition::CO1> c_;
    event_t l1Free_[2], l1Ready_[2], abFree_[2], abReady_[2], cFree_[2], cReady_[2];
    uint32_t packet_ = 0, output_ = 0;
    AscendC::TBuf<AscendC::TPosition::B1> right_;
    event_t rightFree_, rightReady_;
    bool residentRight_ = false;

    __aicore__ inline void Load(GM_ADDR ap, GM_ADDR bp, uint32_t as, uint32_t bs,
                                uint32_t m, uint32_t validM, uint32_t validK,
                                uint32_t begin, bool ta, uint32_t validN,
                                uint32_t slot) {
        using namespace AscendC;
        WaitFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
        auto al = l1_.Get<float>()[slot * L1_SLOT_FLOATS];
        auto bl = al[4096];
        // Zero the whole L1 slot (A+B) whenever any part stays unwritten: the MMAD
        // k is always 64, so unread rows/cols must contribute zeros, not garbage.
        if (validM != m || validK != PACKET_K || validN != N) {
            InitConstValueParams<float> zero(1, (4096 + 64 * N) / 8, 0, 0.f);
            InitConstValue(al, zero);
            PipeBarrier<PIPE_MTE2>();
        }
        GlobalTensor<float> ag, bg;
        ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ap));
        bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bp));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.dstNzNStride = 1;
        cp.nValue = ta ? validK : validM;
        cp.dValue = ta ? validM : validK;
        cp.srcDValue = as;
        cp.dstNzC0Stride = ta ? PACKET_K : m;
        DataCopy(al, ag[ta ? uint64_t(begin) * as : begin], cp);
        if (!(residentRight_ && Q == 128 && N == 64)) {
            cp.nValue = validK;
            cp.dValue = validN;
            cp.srcDValue = bs;
            // C0 groups span the complete 64-row reduction. Using N here only
            // worked when N==64; N32 overlapped groups at a 32-row pitch.
            cp.dstNzC0Stride = PACKET_K;
            DataCopy(bl, bg[uint64_t(begin) * bs], cp);
        }
        SetFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
    }

public:
    __aicore__ explicit Cube(AscendC::TPipe &pipe) : pipe_(pipe) {}
    __aicore__ inline void Init() {
        using namespace AscendC;
        pipe_.InitBuffer(l1_, 2 * L1_SLOT_FLOATS * sizeof(float));
        pipe_.InitBuffer(a_, 32768);
        pipe_.InitBuffer(b_, 2 * L0B_FLOATS * sizeof(float));
        pipe_.InitBuffer(c_, 2 * L0C_FLOATS * sizeof(float));
        SetHF32Mode(false);
        pipe_.InitBuffer(right_, 64 * N * sizeof(float));
        rightFree_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
        rightReady_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
        SetFlag<HardEvent::MTE1_MTE2>(rightFree_);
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
    }
    // One S2 window: preserve right until all output K blocks consumed it.
    __aicore__ inline void BeginRight(GM_ADDR src, uint32_t rows) {
        using namespace AscendC;
        WaitFlag<HardEvent::MTE1_MTE2>(rightFree_);
        auto dst = right_.Get<float>();
        if (rows < PACKET_ROWS) {
            InitConstValueParams<float> zero(1, 64 * N / 8, 0, 0.f);
            InitConstValue(dst, zero);
            PipeBarrier<PIPE_MTE2>();
        }
        GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        Nd2NzParams cp{};
        cp.ndNum = 1;
        cp.nValue = rows;
        cp.dValue = N;
        cp.srcDValue = N;
        cp.dstNzC0Stride = PACKET_K;
        cp.dstNzNStride = 1;
        DataCopy(dst, gm, cp);
        SetFlag<HardEvent::MTE2_MTE1>(rightReady_);
        WaitFlag<HardEvent::MTE2_MTE1>(rightReady_);
        residentRight_ = true;
    }
    __aicore__ inline void EndRight() {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(rightFree_);
        residentRight_ = false;
    }
    // A: [validM,k] or physical [k,validM]; B: [k,N]. dst must provide
    // ceil(validM/16)*16 rows; valid M is copied out by the vector side.
    // as/bs/ds are GM row strides in floats; k is the reduction extent (K for WH,
    // token count for D). ta=true loads A transposed (kg^T @ right).
    __aicore__ inline void Multiply(GM_ADDR ap, GM_ADDR bp, GM_ADDR dst,
                                    uint32_t as, uint32_t bs, uint32_t ds,
                                    uint32_t validM, uint32_t k, bool ta = false,
                                    uint32_t validN = N) {
        using namespace AscendC;
        const uint32_t m = (!ta && validM <= 16) ? 32U : ((validM + 15) / 16 * 16);
        const uint32_t cs = output_++ % 2;
        auto cl = c_.Get<float>()[cs * L0C_FLOATS];
        WaitFlag<HardEvent::FIX_M>(cFree_[cs]);
        Load(ap, bp, as, bs, m, validM, k < PACKET_K ? k : PACKET_K, 0,
             ta, validN, packet_ % 2);
        for (uint32_t begin = 0; begin < k; begin += PACKET_K, ++packet_) {
            uint32_t slot = packet_ % 2;
            if (begin + PACKET_K < k) {
                Load(ap, bp, as, bs, m, validM, k - begin - PACKET_K < PACKET_K ? k - begin - PACKET_K : PACKET_K,
                     begin + PACKET_K, ta, validN, (packet_ + 1) % 2);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(l1Ready_[slot]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[slot]);
            auto al = l1_.Get<float>()[slot * L1_SLOT_FLOATS];
            auto bl = al[4096];
            auto a2 = a_.Get<float>()[slot * 4096];
            auto b2 = b_.Get<float>()[slot * L0B_FLOATS];
            LoadData3DParamsV2<float> tr{};
            tr.l1H = 1;
            tr.l1W = PACKET_K;
            tr.strideW = tr.strideH = tr.filterW = tr.filterH = 1;
            tr.dilationFilterW = tr.dilationFilterH = 1;
            tr.enTranspose = true;
            tr.mExtension = PACKET_K;
            if (ta) {
                tr.channelSize = m;
                tr.kExtension = m;
                LoadData(a2, al, tr);
            } else {
                LoadData2DParams ld{};
                ld.repeatTimes = 8;
                ld.srcStride = m / 16;
                for (uint32_t r = 0; r < m / 16; ++r) {
                    LoadData(a2[r * 1024], al[r * 128], ld);
                    PipeBarrier<PIPE_MTE1>();
                }
            }
            tr.channelSize = N;
            // B2's Load3D extension axes are channel width then physical K.
            // The L1 C0 stride above is the physical K extent, even for N32.
            tr.kExtension = N;
            tr.mExtension = PACKET_K;
            tr.l1W = PACKET_K;
            if (residentRight_) {
                LoadData(b2, right_.Get<float>(), tr);
            } else {
                LoadData(b2, bl, tr);
            }
            SetFlag<HardEvent::MTE1_MTE2>(l1Free_[slot]);
            SetFlag<HardEvent::MTE1_M>(abReady_[slot]);
            WaitFlag<HardEvent::MTE1_M>(abReady_[slot]);
            MmadParams mm{};
            mm.m = m;
            mm.n = N;
            mm.k = PACKET_K;
            mm.cmatrixInitVal = begin == 0;
            mm.kDirectionAlign = ta;
            Mmad(cl, a2, b2, mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[slot]);
        }
        SetFlag<HardEvent::M_FIX>(cReady_[cs]);
        WaitFlag<HardEvent::M_FIX>(cReady_[cs]);
        GlobalTensor<float> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        auto fp = FixpipeParamsV220(N, m, m, ds, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(out, cl, fp);
        SetFlag<HardEvent::FIX_M>(cFree_[cs]);
    }
    __aicore__ inline void End() {
        using namespace AscendC;
        WaitFlag<HardEvent::MTE1_MTE2>(rightFree_);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(rightFree_);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(rightReady_);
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
} // namespace GDN::Arch22::FwdHGen
