// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
#ifdef FLA_CP_OVERLAP_SCAN
// Each half of an evicted bank has a fixed W/U/Kg/Aqk/gk layout.
constexpr int BANK_TILES = TileCache<CACHE_TILES>::Capacity - CACHE_TILES;
static_assert(LOCAL_X && K == 2 * BT && BANK_TILES % 2 == 0);
constexpr int BANK_ROWS = BANK_TILES * (3 * BT + BT / 2 + 2);

__aicore__ inline GM_ADDR FutureRows(GM_ADDR head, int stride, int perHead, int batch, int lane, int primary)
{
    const int delta = (1 + batch / perHead) * primary;
    const int r = (batch % perHead) * BANK_ROWS + lane * (BANK_ROWS / 2);
    return head + static_cast<uint64_t>(r) * stride * 2 + delta * K * 2;
}

#endif

// Offsets in the copy and multiply helpers count elements. W, Qg, Kg and Aqk occupy 56 KiB
// in L0A. H and X occupy 48 KiB in L0B and each has two consumers.
// The three L0C ranges [0,32), [32,64), [64,128) KiB have one Fixpipe each.
struct OutputCube {
    __aicore__ inline LocalTensor<bfloat16_t> L1()
    {
        return LocalTensor<bfloat16_t>(TPosition::A1, 0, 65536);
    }

    __aicore__ inline LocalTensor<bfloat16_t> L0A()
    {
        return LocalTensor<bfloat16_t>(TPosition::A2, 0, 32768);
    }

    __aicore__ inline LocalTensor<bfloat16_t> L0B()
    {
        return LocalTensor<bfloat16_t>(TPosition::B2, 0, 32768);
    }

    __aicore__ inline LocalTensor<float> L0C()
    {
        return LocalTensor<float>(TPosition::CO1, 0, 32768);
    }

    template<int Rows, int Cols>
    __aicore__ inline void Copy(int off, GM_ADDR src, int pitch = Cols)
    {
        Nd2NzParams p{};
        p.ndNum = p.dstNzNStride = 1;
        p.nValue = p.dstNzC0Stride = Rows;
        p.dValue = Cols;
        p.srcDValue = pitch;
        DataCopy(L1()[off], Gm<bfloat16_t>(src), p);
    }

    template<int Depth>
    __aicore__ inline void LoadLeft(int off)
    {
        LoadData2DParams p{};
        p.repeatTimes = Depth / 16;
        p.srcStride = BT / 16;
        for (int i = 0; i < BT; i += 16) {
            LoadData(L0A()[off + i * Depth], L1()[off + i * 16], p);
        }
    }

    template<int Depth, int Width = K>
    __aicore__ inline void LoadRight(int off)
    {
        LoadData3DParamsV2<bfloat16_t> p{};
        p.l1H = p.strideW = p.strideH = p.filterW = p.filterH = 1;
        p.dilationFilterW = p.dilationFilterH = 1;
        p.l1W = p.mExtension = Depth;
        p.channelSize = p.kExtension = Width;
        p.enTranspose = true;
        LoadData(L0B()[off], L1()[32768 + off], p);
    }

    template<int Rows, int Depth, bool Init = true, int Width = K>
    __aicore__ inline void Gemm(int lhs, int rhs, int dst)
    {
        MmadParams mm{};
        mm.m = Rows;
        mm.k = Depth;
        mm.n = Width;
        mm.cmatrixInitVal = Init;
        Mmad(L0C()[dst], L0A()[lhs], L0B()[rhs], mm);
    }

    template<class T, int Rows, int Width = K>
    __aicore__ inline void Write(int off, GM_ADDR dst, int valid, int stride)
    {
        auto p = FixpipeParamsV220(Width, valid, Rows, stride, false);
        p.quantPre = sizeof(T) == 4 ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
        Fixpipe<T, float, CFG_ROW_MAJOR>(Gm<T>(dst), L0C()[off], p);
    }

    // Prepare owns two immutable BF16 identity matrices per lane. Lane zero's
    // first copy is at a fixed offset in this group's private workspace.
    static constexpr int I_POS = 3 * TILE + BT * BT;
    static constexpr int U_POS = K * K + TILE;
    __aicore__ inline void PrepareI(__gm__ ScanCache& s)
    {
        Copy<BT, BT>(I_POS, Bytes(s.prepare) + KdaPrepare::Arch22::Eye);
    }

    template<int Width>
    __aicore__ inline void FinishResidual(TPipe& pipe)
    {
        // [-W]H and I*U accumulate into one FP32 result. The only Fixpipe
        // converts X to BF16, directly to the K=64, N=Width NZ tile in L1.
        Gemm<BT, BT, false, Width>(I_POS, U_POS, 0);
        Fence<HardEvent::M_FIX>(pipe);
        auto params = FixpipeParamsV220(Width, BT, BT, BT, false);
        params.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, KdaPrepare::Arch22::NzOutput>(L1()[49152], L0C(), params);
    }

    __aicore__ inline void LoadQuery(__gm__ ScanCache& s, int t, GM_ADDR out, int stride, int valid,
                                    GM_ADDR tail = nullptr)
    {
        if constexpr (!OVERLAP_SCAN) {
            Copy<BT, K>(TILE, Bytes(s.qg + t * TILE));
        } else if (valid == BT) {
            // This head owns the output rows until this tile's final write.
            Nd2NzParams qg{};
            qg.ndNum = qg.dstNzNStride = 1;
            qg.nValue = qg.dstNzC0Stride = BT;
            qg.dValue = K;
            qg.srcDValue = stride;
            DataCopy(L1()[TILE], Gm<bfloat16_t>(out), qg);
        } else {
            Copy<BT, K>(TILE, tail ? tail : Bytes(s.qg));
        }
    }

    template<bool Mate = false, int Width = K, bool Ragged = false>
    __aicore__ inline void LocalStep(TPipe& pipe, __gm__ ScanCache& s,
                                      int t, GM_ADDR out, int stride, GM_ADDR saved,
                                      __gm__ ScanGroup* group = nullptr, int column = 0, int valid = BT)
    {
        // Direct ND-to-NZ reads avoid restoring the three largest matrices.
        // Column workers share immutable inputs but own separate state and deltas.
        auto& scratch = Width == K ? s : group->cache;
        const int pitch = saved ? stride : K;
#ifdef FLA_CP_OVERLAP_SCAN
        const int step = stride * (BANK_TILES / 2) * BT * 2;
#else
        constexpr int step = 0;
#endif
        Copy<BT, K>(0, saved ? saved : Bytes(s.w + t * TILE), pitch);
        if constexpr (Width == K) {
            Copy<BT, K>(32768 + U_POS, saved ? saved + step : Bytes(s.u + t * TILE), pitch);
        } else {
            // A partial column tile cannot borrow a full strided output tile.
            if (Ragged && valid < BT) {
                Copy<BT, Width>(32768 + U_POS, Bytes(s.x + column), K);
            } else {
                Copy<BT, Width>(32768 + U_POS, out, stride);
            }
        }
#ifndef FLA_CP_SCAN_VARIANT
        CrossCoreWaitFlag<2, PIPE_MTE2>(Mate ? 1 : 0);
        Copy<K, Width>(32768, Mate ? Bytes(group->w) : Bytes(scratch.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(0);
        LoadRight<K, Width>(0);
#endif
        if constexpr (Width == K) {
            LoadQuery(s, t, out, stride, Ragged ? valid : BT, Ragged && Mate ? Bytes(s.x) : nullptr);
        } else {
            Copy<BT, K>(TILE, Ragged && valid < BT ? Bytes(s.qg) : Bytes(s.u + t * TILE));
        }
        Copy<BT, BT>(3 * TILE, Bytes(s.aqk + t * BT * BT));
        Copy<BT, K>(2 * TILE, saved ? saved + 2 * step : Bytes(s.kg + t * TILE), pitch);
#ifdef FLA_CP_SCAN_VARIANT
        // On the scan path, the window or suffix join owns all five
        // prepared inputs. Only the BF16 shadow depends on the vector
        // update. It is still read strictly after its original signal.
        CrossCoreWaitFlag<2, PIPE_MTE2>(Mate ? 1 : 0);
        Copy<K, Width>(32768, Mate ? Bytes(group->w) : Bytes(scratch.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(0);
        LoadRight<K, Width>(0);
#endif
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K, true, Width>(0, 0, 0);
        LoadLeft<BT>(I_POS);
        LoadRight<BT, Width>(U_POS);
        Fence<HardEvent::MTE1_M>(pipe);
        FinishResidual<Width>(pipe);
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(TILE);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K, true, Width>(TILE, 0, TILE);
        LoadLeft<BT>(3 * TILE);
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A()[2 * TILE], L1()[2 * TILE], tr);
        Fence<HardEvent::FIX_MTE1>(pipe);
        LoadRight<BT, Width>(K * K);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K, BT, true, Width>(2 * TILE, K * K, 2 * TILE);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K, Width>(2 * TILE, Mate ? Bytes(group->right.a) : Bytes(scratch.delta), K, Width);
        CrossCoreSetFlag<2, PIPE_FIX>(Mate ? 2 : 3);
        Gemm<BT, BT, false, Width>(3 * TILE, K * K, TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<bfloat16_t, BT, Width>(TILE, out, Ragged ? valid : BT, stride);
        Fence<HardEvent::FIX_M>(pipe);
    }

    __aicore__ inline void Step(TPipe& pipe, __gm__ ScanCache& s,
                                int t, GM_ADDR out, int valid, int stride, GM_ADDR tail = nullptr)
    {
        Copy<BT, K>(0, Bytes(s.w + t * TILE));
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        Copy<K, K>(32768, Bytes(s.shadow));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(0);
        LoadRight<K>(0);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K>(0, 0, 0);
        LoadQuery(s, t, out, stride, valid, tail);
        Copy<BT, BT>(3 * TILE, Bytes(s.aqk + t * BT * BT));
        if (valid == BT) {
            Copy<BT, K>(2 * TILE, Bytes(s.kg + t * TILE));
        }
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, BT>(0, Bytes(s.product), BT, K);
        CrossCoreSetFlag<2, PIPE_FIX>(1);
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadLeft<K>(TILE);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<BT, K>(TILE, 0, TILE);
        LoadLeft<BT>(3 * TILE);
        CrossCoreWaitFlag<2, PIPE_MTE2>(2);
        // Tail rows of Kg are zeroed by the AIV before it publishes X.
        if (valid != BT) {
            Copy<BT, K>(2 * TILE, Bytes(s.kg + t * TILE));
        }
        Copy<BT, K>(49152, Bytes(s.x));
        Fence<HardEvent::MTE2_MTE1>(pipe);
        LoadData2DParams tr{};
        tr.ifTranspose = true;
        tr.repeatTimes = TILE / 256;
        tr.srcStride = 1;
        LoadData(L0A()[2 * TILE], L1()[2 * TILE], tr);
        LoadRight<BT>(K * K);
        Fence<HardEvent::MTE1_MTE2>(pipe);
        Fence<HardEvent::MTE1_M>(pipe);
        Gemm<K, BT>(2 * TILE, K * K, 2 * TILE);
        Fence<HardEvent::M_FIX>(pipe);
        Write<float, K>(2 * TILE, Bytes(s.delta), K, K);
        CrossCoreSetFlag<2, PIPE_FIX>(3);
        // AIV can advance H while the Cube finishes the output. X remains
        // in L0B until the final multiply. No second GM read is needed.
        Gemm<BT, BT, false>(3 * TILE, K * K, TILE);
        Fence<HardEvent::M_MTE1>(pipe);
        Fence<HardEvent::M_FIX>(pipe);
        Write<bfloat16_t, BT>(TILE, out, valid, stride);
        Fence<HardEvent::FIX_M>(pipe);
    }
};
