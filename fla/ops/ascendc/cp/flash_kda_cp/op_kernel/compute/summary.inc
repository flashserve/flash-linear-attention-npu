// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c3.h. Keep declaration order.
#ifdef FLA_CP_BF16_SUMMARY
// Keep the two FP32 state slices alive through the batch. A nonzero
// start resumes both matrices from the previous batch, including at tile zero.
// With A = I the stored -W is already the rounded signed T1.
__aicore__ inline void AdvanceSummary(__gm__ ScanGroup& group, __gm__ Summary& seed, int start, int count, int span,
                                      const PrepareJoin* join = nullptr, int alternate = 0, __gm__ ScanCache* extra = nullptr)
{
    auto& s = extra ? *extra : group.cache;
    TPipe pipe;
    if ASCEND_IS_AIC {
        SetHF32Mode(HF32Mode::DISABLE);
        SummaryCube core;
        core.PrepareI(s);
        bool ready = false;
        for (int tile = 0; tile < count; ++tile) {
            if (join && tile == join->tile) join->Wait(group);
            // The first actual access to a helper or tail tile must
            // follow its join or its padding publication respectively.
            const bool first = !start && !tile;
            const bool more = !first && tile + 1 < count && (tile + 2) * BT <= span &&
                              (!join || tile + 1 != join->tile);
            const int next = more ? CacheIndex(s, tile + 1, alternate) : -1;
            core.Step(pipe, group, s, CacheIndex(s, tile, alternate), first, span - tile * BT < BT, ready, next);
            ready = more;
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int row = lane * HALF_H;
        const int tok = lane * HALF_X;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> a(TPosition::VECCALC, 32768, HALF_H);
        LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 65536, HALF_H);
        LocalTensor<bfloat16_t> snap(TPosition::VECCALC, 81920, HALF_H);

        LocalTensor<float> work(TPosition::VECCALC, 131072, HALF_H);
        LocalTensor<float> decay(TPosition::VECCALC, 163840, K / 2);
        LocalTensor<float> factors(TPosition::VECCALC, 164096, 512);

        DataCopy(b, Gm<float>(start ? Bytes(group.right.b) : Bytes(seed.b))[row], HALF_H);
        DataCopy(a, Gm<float>(start ? Bytes(group.right.a) : Bytes(seed.a))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        for (int tile = 0; tile < count; ++tile) {
            const int slot = CacheIndex(s, tile, alternate);
            if (join && tile == join->tile) join->Wait(group);
            const int valid = span - tile * BT < BT ? span - tile * BT : BT;
            const int off = slot * TILE + tok;
            const int begin = lane * (BT / 2);
            const int live = valid > begin ? (valid - begin) * K : 0;
            if (valid < BT) {
                if (live < HALF_X) {
                    Duplicate(tmp, bfloat16_t(0), HALF_X - live);
                    Fence<HardEvent::V_MTE3>(pipe);
                    DataCopy(Gm<bfloat16_t>(Bytes(s.u))[off + live], tmp, HALF_X - live);
                    DataCopy(Gm<bfloat16_t>(Bytes(s.w))[off + live], tmp, HALF_X - live);
                    DataCopy(Gm<bfloat16_t>(Bytes(s.kg))[off + live], tmp, HALF_X - live);
                    Fence<HardEvent::MTE3_V>(pipe);
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(2);
            }
            if (!tile || valid < BT) {
                Cast(tmp, b, RoundMode::CAST_RINT, HALF_H);
                Fence<HardEvent::V_MTE3>(pipe);
                DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
                CrossCoreSetFlag<2, PIPE_MTE3>(0);
            }
            if (start || tile) {
                Cast(snap, a, RoundMode::CAST_RINT, HALF_H);
                Fence<HardEvent::V_MTE3>(pipe);
                DataCopy(Gm<bfloat16_t>(Bytes(group.w))[row], snap, HALF_H);
                CrossCoreSetFlag<2, PIPE_MTE3>(7);
            }
            DataCopy(decay, Gm<float>(Bytes(s.gk))[slot * K + lane * K / 2], K / 2);
            Fence<HardEvent::MTE2_V>(pipe);
            Exp(decay, decay, K / 2);
            PipeBarrier<PIPE_V>();
            Brcb(factors, decay, 8, {1, 8});
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams p{1, 1, 0, 16, 16, 1};
            Mul(a, a, factors, 64, K / 2, p);
            Mul(a[64], a[64], factors, 64, K / 2, p);
            Mul(b, b, factors, 64, K / 2, p);
            Mul(b[64], b[64], factors, 64, K / 2, p);
            Fence<HardEvent::V_MTE2>(pipe);
            CrossCoreWaitFlag<2, PIPE_MTE2>(5);
            DataCopy(work, Gm<float>(Bytes(s.delta))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            Add(b, b, work, HALF_H);
            // B is final for this tile, while the independent A update
            // may still be in flight. Keep the FP32 value live in UB.
            // A short last tile needs tmp for padding before publication.
            if (tile + 1 < count && (tile + 2) * BT <= span) {
                Fence<HardEvent::MTE3_V>(pipe);
                PipeBarrier<PIPE_V>();
                Cast(tmp, b, RoundMode::CAST_RINT, HALF_H);
                Fence<HardEvent::V_MTE3>(pipe);
                DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
                CrossCoreSetFlag<2, PIPE_MTE3>(0);
            }
            Fence<HardEvent::V_MTE2>(pipe);
            CrossCoreWaitFlag<2, PIPE_MTE2>(3);
            DataCopy(work, Gm<float>(Bytes(group.left.a))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            PipeBarrier<PIPE_V>();
            ApplyWeight(a, work, HALF_H);
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE3_MTE2>(pipe);
            Fence<HardEvent::MTE3_V>(pipe);
        }
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(Bytes(group.right.a))[row], a, HALF_H);
        DataCopy(Gm<float>(Bytes(group.right.b))[row], b, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}
#else
// Both paths reuse tmp after the current shadow has been stored. The
// next tile may be the first one owned by the suffix helper.
__aicore__ inline void NextWeights(TPipe& pipe, __gm__ ScanGroup& group, LocalTensor<bfloat16_t> tmp,
                                   LocalTensor<float> fp, int next, int span, const PrepareJoin* join, int alternate)
{
    Fence<HardEvent::MTE3_MTE2>(pipe);
    Fence<HardEvent::MTE3_V>(pipe);
    if (join && next == join->tile) {
        join->Wait(group);
    }
    PrepareWeights(pipe, group, tmp, fp, next, span, alternate);
}

// Keep B resident through the batch. Compute WA while the vector cores
// form the BF16 residual. The left summary is dead until the first exchange,
// so its two matrices can hold WA and Kg^T WA.
__aicore__ inline void AdvanceSummary(__gm__ ScanGroup& group, __gm__ Summary& seed, int start, int count, int span,
                                      const PrepareJoin* join = nullptr, int alternate = 0,
                                      __gm__ ScanCache* = nullptr)
{
    auto& s = group.cache;
    TPipe pipe;
    if ASCEND_IS_AIC {
        SetHF32Mode(HF32Mode::DISABLE);
        SummaryCube core;
        for (int tile = 0; tile < count; ++tile) {
            const int slot = CacheIndex(s, tile, alternate);
            if (join && tile == join->tile) {
                join->Wait(group);
            }
            if constexpr (PREFETCH_SCAN) {
                core.StepPrefetched(pipe, group, slot, start == 0 && tile == 0, tile != 0);
            } else {
                core.StepSummary(pipe, group, slot, start == 0 && tile == 0);
            }
        }
    }
    if ASCEND_IS_AIV {
        const int lane = GetSubBlockIdx();
        const int row = lane * HALF_H;
        const int tok = lane * HALF_X;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> a(TPosition::VECCALC, 32768, HALF_H);
        LocalTensor<bfloat16_t> tmp(TPosition::VECCALC, 65536, HALF_H);
        LocalTensor<float> fp(TPosition::VECCALC, 81920, TILE);
        LocalTensor<float> residual(TPosition::VECCALC, 114688, HALF_X);
        LocalTensor<float> work(TPosition::VECCALC, 131072, HALF_H);
        LocalTensor<float> decay(TPosition::VECCALC, 163840, K / 2);
        LocalTensor<float> factors(TPosition::VECCALC, 164096, 512);
        LocalTensor<bfloat16_t> u(TPosition::VECCALC, 166144, HALF_X);
        DataCopy(b, Gm<float>(start ? Bytes(group.right.b) : Bytes(seed.b))[row], HALF_H);
        DataCopy(a, Gm<float>(start ? Bytes(group.right.a) : Bytes(seed.a))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        if constexpr (PREFETCH_SCAN) {
            PrepareWeights(pipe, group, tmp, fp, 0, span, alternate);
            PublishWeights(group, fp, tok);
        }
        for (int tile = 0; tile < count; ++tile) {
            const int slot = CacheIndex(s, tile, alternate);
            if (!PREFETCH_SCAN && join && tile == join->tile) {
                join->Wait(group);
            }
            const int valid = span - tile * BT < BT ? span - tile * BT : BT;
            const int off = slot * TILE + tok;
            if constexpr (PREFETCH_SCAN) {
                Fence<HardEvent::MTE3_V>(pipe);
                PipeBarrier<PIPE_V>();
            }
            Cast(tmp, b, RoundMode::CAST_RINT, HALF_H);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(Bytes(s.shadow))[row], tmp, HALF_H);
            CrossCoreSetFlag<2, PIPE_MTE3>(0);
            DataCopy(decay, Gm<float>(Bytes(s.gk))[slot * K + lane * K / 2], K / 2);
            DataCopy(u, Gm<bfloat16_t>(Bytes(s.u))[off], HALF_X);
#if FLA_CP_SCAN_PIPELINE
            const int begin = lane * (BT / 2);
            const int live = valid > begin ? (valid - begin) * K : 0;
            Fence<HardEvent::MTE2_V>(pipe);
#else
            Fence<HardEvent::MTE3_MTE2>(pipe);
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
            DataCopy(Gm<float>(Bytes(group.w))[tok], fp, HALF_X);
            DataCopy(Gm<float>(Bytes(group.kg))[tok], fp[HALF_X], HALF_X);
            CrossCoreSetFlag<2, PIPE_MTE3>(2);
#endif
            if (EARLY_WEIGHTS && tile + 1 < count) {
                NextWeights(pipe, group, tmp, fp, tile + 1, span, join, alternate);
            }
            CrossCoreWaitFlag<2, PIPE_MTE2>(1);
            DataCopy(work, Gm<float>(Bytes(s.product))[tok], HALF_X);
            Cast(residual, u, RoundMode::CAST_NONE, HALF_X);
            Fence<HardEvent::MTE2_V>(pipe);
            PipeBarrier<PIPE_V>();
            ApplyWeight(residual, work, HALF_X);
            PipeBarrier<PIPE_V>();
            Cast(u, residual, RoundMode::CAST_RINT, HALF_X);
            if (live < HALF_X) {
                PipeBarrier<PIPE_V>();
                Duplicate(u[live], bfloat16_t(0), HALF_X - live);
            }
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<bfloat16_t>(Bytes(s.x))[tok], u, HALF_X);
            CrossCoreSetFlag<2, PIPE_MTE3>(4);
            // WB completion proves both current weights have reached L1.
            // Only now may this lane overwrite their GM relay.
            if (EARLY_WEIGHTS && tile + 1 < count) {
                PublishWeights(group, fp, tok);
            }
            Exp(decay, decay, K / 2);
            PipeBarrier<PIPE_V>();
            Brcb(factors, decay, 8, {1, 8});
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams p{1, 1, 0, 16, 16, 1};
            Mul(a, a, factors, 64, K / 2, p);
            Mul(a[64], a[64], factors, 64, K / 2, p);
            Mul(b, b, factors, 64, K / 2, p);
            Mul(b[64], b[64], factors, 64, K / 2, p);
            Fence<HardEvent::V_MTE2>(pipe);
            if (PREFETCH_SCAN && !EARLY_WEIGHTS && tile + 1 < count) {
                NextWeights(pipe, group, tmp, fp, tile + 1, span, join, alternate);
            }
            CrossCoreWaitFlag<2, PIPE_MTE2>(3);
            DataCopy(work, Gm<float>(Bytes(group.left.a))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            PipeBarrier<PIPE_V>();
            ApplyWeight(a, work, HALF_H);
            Fence<HardEvent::V_MTE3>(pipe);
            DataCopy(Gm<float>(Bytes(group.right.a))[row], a, HALF_H);
            if (PREFETCH_SCAN && tile + 1 < count) {
                if constexpr (EARLY_WEIGHTS) {
                    CrossCoreSetFlag<2, PIPE_MTE3>(7);
                } else {
                    PublishWeights(group, fp, tok);
                }
            }
            Fence<HardEvent::V_MTE2>(pipe);
            CrossCoreWaitFlag<2, PIPE_MTE2>(5);
            DataCopy(work, Gm<float>(Bytes(s.delta))[row], HALF_H);
            Fence<HardEvent::MTE2_V>(pipe);
            Add(b, b, work, HALF_H);
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE3_MTE2>(pipe);
            Fence<HardEvent::MTE3_V>(pipe);
        }
        Fence<HardEvent::V_MTE3>(pipe);
        DataCopy(Gm<float>(Bytes(group.right.b))[row], b, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}
#endif
