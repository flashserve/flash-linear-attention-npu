// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
#ifdef FLA_CP_BF16_SUMMARY
// The family Prepare kernel stores -W and initializes the immutable identity.
// R = BF16((-W) BF16(B) + I U), T1 = BF16((-W) BF16(A)).
// Both Kg products accumulate in FP32, so the vector update adds both deltas.
static_assert(LOCAL_X && OVERLAP_SCAN && EARLY_WEIGHTS && K == 2 * BT);
// L1 holds Kg, U, -W, I, B and A. Once B has reached the matrix
// pipe, its L1 bank holds the adjacent NZ outputs R and T1.
struct SummaryCube : OutputCube {
    template<int Slot>
    __aicore__ inline void RoundTile(TPipe& pipe)
    {
        Fence<HardEvent::M_FIX>(pipe);
        auto p = FixpipeParamsV220(K, BT, BT, BT, false);
        p.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t,float,KdaPrepare::Arch22::NzOutput>(L1()[(4 + Slot) * TILE], L0C()[Slot * TILE], p);
    }

    __aicore__ inline void FetchSummary(__gm__ ScanCache& s, int t)
    {
        Copy<BT,K>(2 * TILE, Bytes(s.w + t * TILE));
        Copy<BT,K>(TILE, Bytes(s.u + t * TILE));
        Copy<BT,K>(0, Bytes(s.kg + t * TILE));
    }

    __aicore__ inline void Step(TPipe& pipe, __gm__ ScanGroup& g, __gm__ ScanCache& s, int t, bool first, bool partial,
                                bool ready, int next)
    {
        if (partial) CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        if (!ready) FetchSummary(s, t);
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Copy<K,K>(4 * TILE, Bytes(s.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(2 * TILE);
        LoadRight<K>(0);
        Fence<HardEvent::MTE1_M>(pipe);
        // WB depends only on committed B. WA retains its own state
        // handshake, before the first read of the next rounded A.
        Gemm<BT,K>(2 * TILE, 0, 0);
        if (!first) {
            CrossCoreWaitFlag<2, PIPE_MTE2>(7);
            Copy<K,K>(6 * TILE, Bytes(g.w));
        }
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A(), L1(), tr);
        LoadLeft<BT>(I_POS);
        LoadData3DParamsV2<bfloat16_t> u{};
        u.l1H = u.strideW = u.strideH = u.filterW = u.filterH = 1;
        u.dilationFilterW = u.dilationFilterH = 1;
        u.l1W = u.mExtension = BT;
        u.channelSize = u.kExtension = K;
        u.enTranspose = true;
        Fence<HardEvent::M_MTE1>(pipe);
        LoadData(L0B()[TILE], L1()[TILE], u);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT,BT,false>(I_POS, TILE, 0);
        RoundTile<0>(pipe);
        if (!first) {
            Fence<HardEvent::MTE2_MTE1>(pipe);
            LoadRight<K>(2 * TILE);
            Fence<HardEvent::MTE1_M>(pipe);
            Gemm<BT,K>(2 * TILE, 2 * TILE, TILE);
            // On the identity tile -W is still needed below for T1.
            // Otherwise W, U and Kg have already reached L0A/L0B.
            if (next >= 0) {
                Fence<HardEvent::MTE1_MTE2>(pipe);
                FetchSummary(s, next);
            }
            RoundTile<1>(pipe);
        }
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::FIX_MTE1>(pipe);
        LoadRight<BT>(0);
        Fence<HardEvent::FIX_M>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K,BT>(0, 0, 0);
        LoadData3DParamsV2<bfloat16_t> ld{};
        ld.l1H = ld.strideW = ld.strideH = ld.filterW = ld.filterH = 1;
        ld.dilationFilterW = ld.dilationFilterH = 1;
        ld.l1W = ld.mExtension = BT;
        ld.channelSize = ld.kExtension = K;
        ld.enTranspose = true;
        LoadData(L0B()[TILE], L1()[first ? 2 * TILE : 5 * TILE], ld);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float,K>(0, Bytes(s.delta), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(5);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K,BT>(0, TILE, 2 * TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float,K>(2 * TILE, Bytes(g.left.a), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
        Fence<HardEvent::FIX_M>(pipe);
    }
};
#else
// The BF16 and FP32 parts share L0A and L0B but have disjoint L1 tiles.
// P and WA are single-use L0C results in [0, 32) and [32, 64) KiB.
// Retire both before the 64 KiB FP32 update consumes that L0C region.
struct SummaryCube : OutputCube {
    __aicore__ inline LocalTensor<float> FpL1()
    {
        return LocalTensor<float>(TPosition::A1, 131072, 5 * TILE);
    }

    __aicore__ inline LocalTensor<float> FpLeft()
    {
        return LocalTensor<float>(TPosition::A2, 0, 2 * TILE);
    }

    __aicore__ inline LocalTensor<float> FpRight()
    {
        return LocalTensor<float>(TPosition::B2, 0, 2 * TILE);
    }

    template<int Rows>
    __aicore__ inline void CopyFp(int off, GM_ADDR src)
    {
        Nd2NzParams p{};
        p.ndNum = p.dstNzNStride = 1;
        p.nValue = p.dstNzC0Stride = Rows;
        p.dValue = p.srcDValue = K;
        DataCopy(FpL1()[off], Gm<float>(src), p);
    }

    template<int Depth>
    __aicore__ inline void LoadTransposed(LocalTensor<float> dst, int src)
    {
        LoadData3DParamsV2<float> p{};
        p.l1H = p.strideW = p.strideH = p.filterW = p.filterH = 1;
        p.dilationFilterW = p.dilationFilterH = 1;
        p.l1W = p.mExtension = Depth;
        p.channelSize = p.kExtension = K;
        p.enTranspose = true;
        LoadData(dst, FpL1()[src], p);
    }

    __aicore__ inline void StepPrefetched(TPipe& pipe, __gm__ ScanGroup& g, int t, bool first, bool needA)
    {
        auto& s = g.cache;
        CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        CopyFp<BT>(2 * TILE, Bytes(g.w));
        if constexpr (EARLY_WEIGHTS) {
            // The FP32 state has a separate producer from the two weights.
            // The first tile of each batch already has a committed seed.
            Copy<BT, K>(2 * TILE, Bytes(s.w + t * TILE));
            CopyFp<BT>(3 * TILE, Bytes(g.kg));
            Copy<BT, K>(0, Bytes(s.kg + t * TILE));
            // t is a physical cache index. Only a noninitial logical tile waits.
            if (needA) {
                CrossCoreWaitFlag<2, PIPE_MTE2>(7);
            }
        }
        if (!first) {
            CopyFp<K>(0, Bytes(g.right.a));
        }
        Fence<HardEvent::MTE2_MTE1>(pipe);
        if constexpr (!EARLY_WEIGHTS) {
            Copy<BT, K>(2 * TILE, Bytes(s.w + t * TILE));
            CopyFp<BT>(3 * TILE, Bytes(g.kg));
            Copy<BT, K>(0, Bytes(s.kg + t * TILE));
        }
        MmadParams mm{};
        mm.cmatrixInitVal = true;
        mm.n = K;
        if (!first) {
            LoadTransposed<K>(FpRight(), 0);
            LoadData2DParams ld{};
            ld.repeatTimes = K / 8;
            ld.srcStride = BT / 16;
            for (int r = 0; r < BT; r += 16) {
                LoadData(FpLeft()[r * K], FpL1()[2 * TILE + r * 8], ld);
            }
            Fence<HardEvent::MTE1_M>(pipe);
            mm.m = BT;
            mm.k = K;
            Mmad(L0C()[TILE], FpLeft(), FpRight(), mm);
            Fence<HardEvent::M_FIX>(pipe);
            Write<float, BT>(TILE, Bytes(g.left.b), BT, K);
        }
        if constexpr (!EARLY_WEIGHTS) {
            Fence<HardEvent::MTE2_MTE1>(pipe);
        }
        LoadLeft<K>(2 * TILE);
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Copy<K, K>(32768, Bytes(s.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        if (!first) {
            Fence<HardEvent::FIX_MTE2>(pipe);
            CopyFp<BT>(4 * TILE, Bytes(g.left.b));
            Fence<HardEvent::M_MTE1>(pipe);
        }
        LoadRight<K>(0);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K>(2 * TILE, 0, 0);
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A(), L1(), tr);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, BT>(0, Bytes(s.product), BT, K);
        CrossCoreSetFlag<2, PIPE_FIX>(1);
        Fence<HardEvent::M_MTE1>(pipe);
        LoadTransposed<BT>(FpLeft()[TILE], 3 * TILE);
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadTransposed<BT>(FpRight(), first ? 2 * TILE : 4 * TILE);
        Fence<HardEvent::MTE1_M>(pipe);
        Fence<HardEvent::FIX_M>(pipe);
        mm.m = K;
        mm.k = BT;
        Mmad(L0C(), FpLeft()[TILE], FpRight(), mm);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(0, Bytes(g.left.a), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
        CrossCoreWaitFlag<2, PIPE_MTE2>(4);
        Copy<BT, K>(49152, Bytes(s.x));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadRight<BT>(K * K);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K, BT>(0, K * K, 2 * TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(2 * TILE, Bytes(s.delta), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(5);
        Fence<HardEvent::FIX_M>(pipe);
    }

    __aicore__ inline void StepSummary(TPipe& pipe, __gm__ ScanGroup& g, int t, bool first)
    {
        auto& s = g.cache;
        Copy<BT, K>(0, Bytes(s.w + t * TILE));
        // Publishing BF16 B also orders the previous FP32 A store.
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Copy<K, K>(32768, Bytes(s.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        if (!first) {
            CopyFp<K>(0, Bytes(g.right.a));
        }
        LoadLeft<K>(0);
        LoadRight<K>(0);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K>(0, 0, 0);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, BT>(0, Bytes(s.product), BT, K);
        CrossCoreSetFlag<2, PIPE_FIX>(1);
        Fence<HardEvent::M_MTE1>(pipe);
        if (!first) {
            Fence<HardEvent::MTE2_MTE1>(pipe);
            LoadTransposed<K>(FpRight(), 0);
        }
        CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        CopyFp<BT>(2 * TILE, Bytes(g.w));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        CopyFp<BT>(3 * TILE, Bytes(g.kg));
        Copy<BT, K>(2 * TILE, Bytes(s.kg + t * TILE));
        MmadParams mm{};
        mm.cmatrixInitVal = true;
        mm.n = K;
        if (!first) {
            LoadData2DParams ld{};
            ld.repeatTimes = K / 8;
            ld.srcStride = BT / 16;
            for (int r = 0; r < BT; r += 16) {
                LoadData(FpLeft()[r * K], FpL1()[2 * TILE + r * 8], ld);
            }
            Fence<HardEvent::MTE1_M>(pipe);
            mm.m = BT;
            mm.k = K;
            Mmad(L0C()[TILE], FpLeft(), FpRight(), mm);
            Fence<HardEvent::M_FIX>(pipe);
            Write<float, BT>(TILE, Bytes(g.left.b), BT, K);
        }
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadTransposed<BT>(FpLeft()[TILE], 3 * TILE);
        if (!first) {
            // WA must remain IEEE FP32. The GM relay is loaded after Fixpipe.
            Fence<HardEvent::FIX_MTE2>(pipe);
            CopyFp<BT>(4 * TILE, Bytes(g.left.b));
            Fence<HardEvent::MTE2_MTE1>(pipe);
            Fence<HardEvent::M_MTE1>(pipe);
        }
        LoadTransposed<BT>(FpRight(), first ? 2 * TILE : 4 * TILE);
        // The second BF16 GEMM uses the lower half of L0A, never Kg_FP32.
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A(), L1()[2 * TILE], tr);
        Fence<HardEvent::MTE1_M>(pipe);
        Fence<HardEvent::FIX_M>(pipe);
        mm.m = K;
        mm.k = BT;
        Mmad(L0C(), FpLeft()[TILE], FpRight(), mm);
        CrossCoreWaitFlag<2, PIPE_MTE2>(4);
        Copy<BT, K>(49152, Bytes(s.x));
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(0, Bytes(g.left.a), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadRight<BT>(K * K);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K, BT>(0, K * K, 2 * TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(2 * TILE, Bytes(s.delta), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(5);
        Fence<HardEvent::FIX_M>(pipe);
    }
};

__aicore__ inline void PrepareWeights(TPipe& pipe, __gm__ ScanGroup& group,
                                  LocalTensor<bfloat16_t> tmp, LocalTensor<float> fp, int tile, int span, int alternate)
{
    auto& s = group.cache;
    const int lane = GetSubBlockIdx();
    const int tok = lane * HALF_X;
    const int off = CacheIndex(s, tile, alternate) * TILE + tok;
    const int valid = span - tile * BT < BT ? span - tile * BT : BT;
    DataCopy(tmp, Gm<bfloat16_t>(Bytes(s.w))[off], HALF_X);
    DataCopy(tmp[HALF_X], Gm<bfloat16_t>(Bytes(s.kg))[off], HALF_X);
    Fence<HardEvent::MTE2_V>(pipe);
    const int begin = lane * (BT / 2);
    const int live = valid > begin ? (valid - begin) * K : 0;
    if (live < HALF_X) {
        Duplicate(tmp[live], bfloat16_t(0), HALF_X - live);
        Duplicate(tmp[HALF_X + live], bfloat16_t(0), HALF_X - live);
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<bfloat16_t>(Bytes(s.kg))[off + live], tmp[HALF_X + live], HALF_X - live);
    }
    Cast(fp, tmp, RoundMode::CAST_NONE, TILE);
    Fence<HardEvent::V_MTE3>(pipe);
}

__aicore__ inline void PublishWeights(__gm__ ScanGroup& group, LocalTensor<float> fp, int tok)
{
    DataCopy(Gm<float>(Bytes(group.w))[tok], fp, HALF_X);
    DataCopy(Gm<float>(Bytes(group.kg))[tok], fp[HALF_X], HALF_X);
    CrossCoreSetFlag<2, PIPE_MTE3>(2);
}
#endif
