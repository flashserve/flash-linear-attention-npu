/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#pragma once

#include "kernel_operator.h"
#include "../../common/chunk_gated_delta_rule_fwd_32_tiling_data.h"

namespace GdnC32Arch22 {
using namespace AscendC;
using BF = bfloat16_t;
using Meta = ChunkGatedDeltaRuleFwd32TilingData;

// A core group owns the same (sequence, value head) up to the final state.
// GM is the explicit handoff between the two AIVs and the AIC on DAV_2201.
// Offsets are elements relative to the BF16 / FP32 banks respectively.
constexpr int D = 128;
constexpr int BT = 32;
constexpr int PANEL = BT * D;
constexpr int SQUARE = BT * BT;
constexpr int STATE = D * D;
enum Panel {
    Q = 0, K = PANEL, KB = K + PANEL, VB = KB + PANEL, H = VB + PANEL,
    INV = H + STATE, ATTN = INV + SQUARE, W = ATTN + SQUARE, U = W + PANEL,
    VN = U + PANEL, VD = VN + PANEL, END_BF = VD + PANEL
};
enum Product {
    KK = 0, QK = SQUARE, WH = QK + SQUARE, QH = WH + PANEL,
    AV = QH + PANEL, DH = AV + PANEL, EG = DH + STATE, DECAY = EG + BT, END_F32 = DECAY + BT
};
static_assert(END_BF * sizeof(BF) + END_F32 * sizeof(float) <= GDN_C32_ARCH22_SCRATCH_BYTES);

struct Exchange {
    GlobalTensor<BF> b;
    GlobalTensor<float> f;
    __aicore__ inline void Init(GM_ADDR ws, uint32_t core)
    {
        GM_ADDR base = ws + core * GDN_C32_ARCH22_SCRATCH_BYTES;
        b.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(base));
        f.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(base + END_BF * sizeof(BF)));
    }
};

class Cube : public Exchange {
    TBuf<TPosition::A1> left, right;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;

    __aicore__ inline void Upload(LocalTensor<BF> dst, int offset, int rows, int cols)
    {
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = cols;
        p.srcDValue = cols;
        p.dstNzNStride = 1;
        p.dstNzC0Stride = rows;
        DataCopy(dst, b[offset], p);
    }

    // Both operands enter L1 in NZ. Transposition flips the fractal order
    // as well as the 16x16 blocks. L0B is column-major within each block.
    __aicore__ inline void Load(LocalTensor<BF> dst, LocalTensor<BF> src,
                               int rows, int cols, bool trans, bool rhs)
    {
        LoadData2DParams p{};
        p.ifTranspose = rhs != trans;
        p.srcStride = trans ? 1 : rows / 16;
        p.repeatTimes = trans ? rows * cols / 256 : cols / 16;
        int count = trans ? 1 : rows / 16;
        for (int i = 0; i < count; ++i) {
            LoadData(dst[i * 16 * cols], src[i * 256], p);
        }
    }

    template<bool Narrow = false>
    __aicore__ inline void Dot(int x, int y, int dst, int m, int n, int k, bool tx = false, bool ty = false)
    {
        auto a = left.Get<BF>();
        auto r = right.Get<BF>();
        auto ma = l0a.Get<BF>();
        auto mb = l0b.Get<BF>();
        auto c = l0c.Get<float>();
        Upload(a, x, tx ? k : m, tx ? m : k);
        Upload(r, y, ty ? n : k, ty ? k : n);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        Load(ma, a, m, k, tx, false);
        Load(mb, r, k, n, ty, true);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadParams p{};
        p.m = m;
        p.n = n;
        p.k = k;
        p.cmatrixInitVal = true;
        Mmad(c, ma, mb, p);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 out(n, m, m, n, false);
        if constexpr (Narrow) {
            out.quantPre = QuantMode_t::F322BF16;
            Fixpipe<BF, float, CFG_ROW_MAJOR>(b[dst], c, out);
        } else {
            Fixpipe<float, float, CFG_ROW_MAJOR>(f[dst], c, out);
        }
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void Setup(TPipe &pipe)
    {
        pipe.InitBuffer(left, STATE * sizeof(BF));
        pipe.InitBuffer(right, STATE * sizeof(BF));
        pipe.InitBuffer(l0a, STATE * sizeof(BF));
        pipe.InitBuffer(l0b, STATE * sizeof(BF));
        pipe.InitBuffer(l0c, STATE * sizeof(float));
    }

    template<bool Window = false>
    __aicore__ inline void Step(bool vf)
    {
        CrossCoreWaitFlag(0);
        Dot(K, K, KK, BT, BT, D, false, true);
        Dot(Q, K, QK, BT, BT, D, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(1);
        // Independent of the inverse. Overlap the state projection and solve.
        if constexpr (!Window) {
            Dot(Q, H, QH, BT, D, D, false, vf);
        }
        CrossCoreWaitFlag(2);
        Dot<true>(INV, VB, U, BT, D, BT);
        Dot<true>(INV, KB, W, BT, D, BT);
        if constexpr (!Window) {
            Recur<false>(vf);
        }
    }

    template<bool Window>
    __aicore__ inline void Recur(bool vf)
    {
        if constexpr (Window) {
            CrossCoreWaitFlag(0);
        }
        Dot(W, H, WH, BT, D, D, false, vf);
        CrossCoreSetFlag<0x2, PIPE_FIX>(3);
        CrossCoreWaitFlag(4);
        if constexpr (!Window) {
            Dot(ATTN, VN, AV, BT, D, BT);
            CrossCoreSetFlag<0x2, PIPE_FIX>(5);
        }
        Dot(vf ? VD : K, vf ? K : VD, DH, D, D, BT, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(6);
    }

    __aicore__ inline void Project(bool vf)
    {
        Dot(Q, H, QH, BT, D, D, false, vf);
        Dot(ATTN, VN, AV, BT, D, BT);
        CrossCoreSetFlag<0x2, PIPE_FIX>(5);
    }
};
} // namespace GdnC32Arch22
