// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
// Use the wait for X to compute Qg H,
// then accumulate Aqk X in the same L0C and issue just one output Fixpipe.
// The two vectors retain the FP32 state throughout this batch.
#ifdef FLA_CP_EXTENDED
template<bool Load>
__aicore__ inline void TransposeState(TPipe& pipe, LocalTensor<float> src, LocalTensor<float> dst)
{
    constexpr int rows = Load ? K : K/2;
    constexpr int cols = Load ? K/2 : K;
    LocalTensor<uint32_t> offsets(TPosition::VECCALC, 65536, rows);
    for (int r = 0; r < rows; ++r) offsets.SetValue(r, r * cols * sizeof(float));
    Fence<HardEvent::S_V>(pipe);
    for (int c = 0; c < cols; ++c) Gather(dst[c*rows], src, offsets, c*sizeof(float), rows);
    Fence<HardEvent::V_MTE3>(pipe);
}

__aicore__ inline void ExportState(TPipe& pipe, GM_ADDR dst, LocalTensor<float> state,
                                  LocalTensor<float> scratch, bool vk)
{
    const int lane = GetSubBlockIdx();
    if (vk) {
        TransposeState<false>(pipe, state, scratch);
        DataCopy(Gm<float>(dst)[lane*K/2], scratch, DataCopyParams{K, K/16, 0, K/16});
    } else {
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(dst)[lane*HALF_H], state, HALF_H);
    }
    Fence<HardEvent::MTE3_MTE2>(pipe);
    Fence<HardEvent::MTE3_V>(pipe);
}
#endif

__aicore__ inline void Finish(__gm__ ScanGroup& group, GM_ADDR output, int stride, int span,
                              int count, bool carry, int offset = 0, const PrepareJoin* next = nullptr,
                              const PrepareJoin* incoming = nullptr, int alternate = 0,
                              GM_ADDR head = nullptr, int fromRows = 0, int perHead = 0,
                              GM_ADDR entry = nullptr, GM_ADDR tail = nullptr, int primary = FLA_CP_BASE_BANKS,
                              __gm__ ScanCache* extra = nullptr
#ifdef FLA_CP_EXTENDED
                               , GM_ADDR final = nullptr, bool vk = false,
                               const __gm__ Contract::ForwardIO *io = nullptr, uint64_t chunk = 0,
                               uint64_t valueRow = 0, int seedRow = -1
#endif
                               )
{
#ifdef FLA_CP_EXTENDED
    const bool localX = LOCAL_X && !(io && io->corrected);
#else
    constexpr bool localX = LOCAL_X;
#endif
    auto& s = extra ? *extra : group.cache;
    TPipe pipe;
    if ASCEND_IS_AIC {
        OutputCube core;
        if constexpr (LOCAL_X) {
            if (localX && span >= BT) {
                core.PrepareI(s);
            }
        }
        for (int tile = 0; tile < count; ++tile) {
            if (incoming && tile + offset == incoming->tile) {
                incoming->Wait(group);
            }
            int valid = span - tile * BT < BT ? span - tile * BT : BT;
            auto out = output + tile * BT * stride * 2;
            if (localX && valid == BT) {
                GM_ADDR saved = nullptr;
#ifdef FLA_CP_OVERLAP_SCAN
                if (tile < fromRows) {
                    constexpr int half = BANK_TILES / 2;
                    saved = FutureRows(head, stride, perHead, tile / BANK_TILES, (tile % BANK_TILES) / half, primary);
                    saved += (tile % half) * BT * stride * 2;
                }
#endif
                core.LocalStep(pipe, s, CacheIndex(s, tile, alternate, offset), out, stride, saved);
            } else {
                core.Step(pipe, s, CacheIndex(s, tile, alternate, offset), out, valid, stride, tail);
            }
            if (next && tile + 1 == next->tile) {
                next->Release();
            }
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int row = lane * HALF_H;
        const int tok = lane * HALF_X;
        LocalTensor<float> state(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> work(TPosition::VECCALC, 32768, HALF_H);
        LocalTensor<float> residual(TPosition::VECCALC, 65536, HALF_X);
        LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 81920, HALF_H);
        LocalTensor<float> decay(TPosition::VECCALC, 98304, K / 2);
        LocalTensor<float> factors(TPosition::VECCALC, 98560, 512);
        LocalTensor<bfloat16_t> u(TPosition::VECCALC, 100608, HALF_X);
        auto h = Gm<float>(entry ? entry : Bytes(group.left.b))[row];
        DataCopy(state, h, HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
#ifdef FLA_CP_EXTENDED
        if (io && io->h0 && seedRow >= 0)
            ExportState(pipe,reinterpret_cast<GM_ADDR>(io->h0) + uint64_t(seedRow)*STATE_BYTES,state,work,vk);
#endif
        for (int tile = 0; tile < count; ++tile) {
            if (incoming && tile + offset == incoming->tile) {
                incoming->Wait(group);
            }
#ifdef FLA_CP_EXTENDED
            if (io && io->h) {
                // UB residual is dead between tiles. TransposeState borrows
                // its first words for offsets before this tile computes X.
                auto dst = Gm<bfloat16_t>(reinterpret_cast<GM_ADDR>(io->h))[
                    (chunk + uint64_t(tile)*(stride/K))*K*K];
                if (vk) {
                    TransposeState<false>(pipe,state,work);
                    PipeBarrier<PIPE_V>();
                    Cast(tmp,work,RoundMode::CAST_RINT,HALF_H);
                    Fence<HardEvent::V_MTE3>(pipe);
                    DataCopy(dst[lane*K/2],tmp,DataCopyParams{K,K/32,0,K/32});
                } else {
                    Cast(tmp,state,RoundMode::CAST_RINT,HALF_H);
                    Fence<HardEvent::V_MTE3>(pipe);
                    DataCopy(dst[row],tmp,HALF_H);
                }
                Fence<HardEvent::MTE3_V>(pipe);
            }
#endif
            Cast(tmp, state, RoundMode::CAST_RINT, HALF_H);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
            CrossCoreSetFlag<2, PIPE_MTE3>(0);
            if (localX && span - tile * BT >= BT) {
                DataCopy(decay, Gm<float>(Bytes(s.gk))[CacheIndex(s, tile, alternate, offset) * K + lane * K / 2], K / 2);
                Fence<HardEvent::MTE2_V>(pipe);
                Exp(decay, decay, K / 2);
                PipeBarrier<PIPE_V>();
                Brcb(factors, decay, 8, {1, 8});
                PipeBarrier<PIPE_V>();
            } else {
                DataCopy(u, Gm<bfloat16_t>(Bytes(s.u))[CacheIndex(s, tile, alternate, offset) * TILE + tok], HALF_X);
                DataCopy(decay, Gm<float>(Bytes(s.gk))[CacheIndex(s, tile, alternate, offset) * K + lane * K / 2], K / 2);
                Fence<HardEvent::MTE2_V>(pipe);
                Cast(residual, u, RoundMode::CAST_NONE, HALF_X);
                CrossCoreWaitFlag<2, PIPE_MTE2>(1);
#ifdef FLA_CP_EXTENDED
                if (io && io->w) {
                    // Flag 1 retires the cube's shadow read. Preserve
                    // the public positive W despite the private -W cache.
                    const int valid = span - tile*BT - lane*(BT/2);
                    if (valid > 0) {
                        const int n = (valid < BT/2 ? valid : BT/2)*K;
                        Fence<HardEvent::MTE3_MTE2>(pipe);
                        DataCopy(tmp,Gm<bfloat16_t>(Bytes(s.w))[tile*TILE+tok],n);
                        Fence<HardEvent::MTE2_V>(pipe);
                        Cast(work,tmp,RoundMode::CAST_NONE,n);
                        PipeBarrier<PIPE_V>();
                        if constexpr (LOCAL_X) {
                            Muls(work,work,-1.0f,n);
                            PipeBarrier<PIPE_V>();
                        }
                        Cast(tmp,work,RoundMode::CAST_RINT,n);
                        Fence<HardEvent::V_MTE3>(pipe);
                        DataCopy(Gm<bfloat16_t>(reinterpret_cast<GM_ADDR>(io->w))[
                            valueRow*K + tile*TILE + tok],tmp,n);
                        Fence<HardEvent::V_MTE2>(pipe);
                    }
                }
#endif
                DataCopy(work, Gm<float>(Bytes(s.product))[tok], HALF_X);
                Exp(decay, decay, K / 2);
                PipeBarrier<PIPE_V>();
                Brcb(factors, decay, 8, {1, 8});
                Fence<HardEvent::MTE2_V>(pipe);
                ApplyWeight(residual, work, HALF_X);
                PipeBarrier<PIPE_V>();
                Cast(u, residual, RoundMode::CAST_RINT, HALF_X);
                const int live = (span - tile * BT - lane * (BT / 2)) * K;
                if (live < HALF_X) {
                    int n = live > 0 ? live : 0;
                    PipeBarrier<PIPE_V>();
                    Duplicate(u[n], bfloat16_t(0), HALF_X - n);
                    Fence<HardEvent::V_MTE3>(pipe);
                    DataCopy(Gm<bfloat16_t>(Bytes(s.kg))[CacheIndex(s, tile, alternate, offset) * TILE + tok + n], u[n], HALF_X - n);
                }
                Fence<HardEvent::V_MTE3>(pipe);
#ifdef FLA_CP_EXTENDED
                if (io && io->corrected && live > 0) {
                    DataCopy(Gm<bfloat16_t>(reinterpret_cast<GM_ADDR>(io->corrected))[
                        valueRow*K + tile*TILE + tok],u,live < HALF_X ? live : HALF_X);
                }
#endif
                DataCopy(Gm<bfloat16_t>(Bytes(s.x))[tok], u, HALF_X);
                CrossCoreSetFlag<2, PIPE_MTE3>(2);
            }
            BinaryRepeatParams p{1, 1, 0, 16, 16, 1};
            Mul(state, state, factors, 64, K / 2, p);
            Mul(state[64], state[64], factors, 64, K / 2, p);
            Fence<HardEvent::V_MTE2>(pipe);
            CrossCoreWaitFlag<2, PIPE_MTE2>(3);
            DataCopy(work, Gm<float>(Bytes(s.delta))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            PipeBarrier<PIPE_V>();
            Add(state, state, work, HALF_H);
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE3_V>(pipe);
            Fence<HardEvent::MTE3_MTE2>(pipe);
            if (next && tile + 1 == next->tile) {
                next->Release();
            }
        }
        if (carry) {
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(h, state, HALF_H);
            Fence<HardEvent::MTE3_MTE2>(pipe);
            Fence<HardEvent::MTE3_V>(pipe);
        }
#ifdef FLA_CP_EXTENDED
        // Residual storage is dead after the last completed state update.
        if (final) ExportState(pipe,final,state,work,vk);
#endif
    }
}

#ifdef FLA_CP_EXTENDED
__aicore__ inline void FinishExtended(__gm__ ScanGroup& g, GM_ADDR dst, int stride, int span,
                                      int count, bool carry, GM_ADDR final, bool vk,
                                      const __gm__ Contract::ForwardIO *io = nullptr,
                                      uint64_t chunk = 0, uint64_t valueRow = 0, int seedRow = -1)
{
    Finish(g,dst,stride,span,count,carry,0,nullptr,nullptr,0,nullptr,0,0,nullptr,nullptr,
           FLA_CP_BASE_BANKS,nullptr,final,vk,io,chunk,valueRow,seedRow);
}
#endif
