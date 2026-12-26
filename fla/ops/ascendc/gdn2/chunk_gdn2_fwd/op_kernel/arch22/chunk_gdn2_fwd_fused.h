// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
using namespace AscendC;
#define AI __aicore__ inline
template <class T>
AI GlobalTensor<T> gm(GM_ADDR p)
{
    GlobalTensor<T> x;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(p));
    return x;
}
// A group owns a sequence-head. Each vector lane processes L value
// columns. Keep the same mailbox addresses for all specializations so that
// the two engines can overlap preparation and the previous state update.
template <int K, int L, int Width = 2 * L>
struct PanelKernel {
    static constexpr int V = 2 * L;
    static constexpr int Stripes = (Width + V - 1) / V;
    static constexpr int Mask = K < 64 ? K : 64;
    static constexpr int N = L + 16;
    static constexpr int State = K * L;
    static constexpr int Lhs = 32 * K;
    static constexpr int Rhs = N * K;
    static constexpr int Score = Lhs + Rhs;
#ifdef __DAV_C220_CUBE__
    // Same Q and b*K for both value shards. Stream the second
    // RHS into a distinct L1 region and reuse A in L0 across the two products.
    AI static void project(GlobalTensor<float> box)
    {
        LocalTensor<float> l(TPosition::A1, 0, 4096), u(TPosition::B1, 16384, 20480);
        LocalTensor<float> a(TPosition::A2, 0, 4096), b(TPosition::B2, 0, 10240), c(TPosition::CO1, 0, 2560);
        Nd2NzParams nd{};
        nd.ndNum = 1;
        nd.nValue = 32;
        nd.dValue = K;
        nd.srcDValue = K;
        nd.dstNzC0Stride = 32;
        nd.dstNzNStride = 1;
        DataCopy(l, box, nd);
        nd.nValue = N;
        nd.dstNzC0Stride = N;
        DataCopy(u, box[Lhs], nd);
        DataCopy(u[10240], box[17408 + Lhs], nd);
        PipeBarrier<PIPE_ALL>();
        LoadData2DParams ld{};
        ld.repeatTimes = K / 8;
        ld.srcStride = 2;
        LoadData(a, l, ld);
        LoadData(a[16 * K], l[128], ld);
        ld.repeatTimes = N * K / 128;
        ld.srcStride = 1;
        for (int lane = 0; lane < 2; ++lane) {
            LoadData(b, u[lane * 10240], ld);
            PipeBarrier<PIPE_ALL>();
            MmadParams mm{};
            mm.m = 32;
            mm.n = N;
            mm.k = K;
            mm.cmatrixInitVal = true;
            Mmad(c, a, b, mm);
            PipeBarrier<PIPE_ALL>();
            FixpipeParamsV220 fp(N, 32, 32, N, false);
            Fixpipe<float, float, CFG_ROW_MAJOR>(box[lane * 17408 + Score], c, fp);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // Construct Y^T (V x 16) directly in L0A from two independent ND
    // value shards. One FP32 MMAD handles the full rank-16 state increment.
    AI static void update(GlobalTensor<float> box)
    {
        LocalTensor<float> y(TPosition::A1, 0, 2048), kt(TPosition::B1, 8192, 2048);
        LocalTensor<float> a(TPosition::A2, 0, 2048), b(TPosition::B2, 0, 2048), c(TPosition::CO1, 0, 16384);
        Nd2NzParams nd{};
        nd.ndNum = 1;
        nd.nValue = 16;
        nd.dValue = L;
        nd.srcDValue = L;
        nd.dstNzC0Stride = 16;
        nd.dstNzNStride = 1;
        DataCopy(y, box, nd);
        DataCopy(y[L * 16], box[17408], nd);
        nd.dValue = K;
        nd.srcDValue = K;
        DataCopy(kt, box[1024], nd);
        PipeBarrier<PIPE_ALL>();
        LoadData3DParamsV2<float> ld{};
        ld.l1H = 1;
        ld.l1W = 16;
        ld.channelSize = V;
        ld.kExtension = V;
        ld.mExtension = 16;
        ld.strideW = 1;
        ld.strideH = 1;
        ld.filterW = 1;
        ld.filterH = 1;
        ld.dilationFilterW = 1;
        ld.dilationFilterH = 1;
        ld.enTranspose = true;
        LoadData(a, y, ld);
        ld.channelSize = K;
        ld.kExtension = K;
        LoadData(b, kt, ld);
        PipeBarrier<PIPE_ALL>();
        MmadParams mm{};
        mm.m = V;
        mm.n = K;
        mm.k = 16;
        mm.cmatrixInitVal = true;
        Mmad(c, a, b, mm);
        PipeBarrier<PIPE_ALL>();
        FixpipeParamsV220 fp(K, V, V, K, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(box[34816], c, fp);
        PipeBarrier<PIPE_ALL>();
    }
#endif
#ifdef __DAV_C220_VEC__
    using F = LocalTensor<float>;
    using B = LocalTensor<bfloat16_t>;
    AI static F f(int kb)
    {
        return F(TPosition::VECCALC, kb * 1024, 16384);
    }
    AI static B bf(int kb)
    {
        return B(TPosition::VECCALC, kb * 1024, 8192);
    }
    AI static void barrier()
    {
        PipeBarrier<PIPE_ALL>();
    }
    AI static void vb()
    {
        PipeBarrier<PIPE_V>();
    }
    AI static void rows(B dest, GM_ADDR src, uint64_t off, int n, int pitch, int width)
    {
        DataCopy(dest, gm<bfloat16_t>(src)[off],
                 DataCopyParams{(uint16_t)n, (uint16_t)(width / 16), (uint16_t)(pitch / 16 - width / 16), 0});
    }
    // Broadcast a K-channel factor over a row-major matrix.
    AI static void rowMul(F dst, F x, F factor, int rows)
    {
        for (int i = 0; i < K; i += 64)
            Mul(dst[i], x[i], factor[i], Mask, rows, BinaryRepeatParams{1, 1, 1, K / 8, K / 8, 0});
    }
    AI static void finishUpdate(int delta, GM_ADDR scratch)
    {
        CrossCoreWaitFlag<2, PIPE_MTE2>(3);
        DataCopy(f(48), gm<float>(scratch)[delta], State);
        barrier();
        Add(f(0), f(0), f(48), State);
        barrier();
    }
    AI static void normalizePanel(F x, int n)
    {
        F work = f(160), sums = f(168), broadcast = f(169);
        Mul(work, x, x, n * K);
        vb();
        if constexpr (K == 128)
            Add(work, work, work[64], Mask, n, BinaryRepeatParams{1, 1, 1, K / 8, K / 8, 16});
        vb();
        WholeReduceSum(sums, work, Mask, n, 1, 1, K / 8);
        vb();
        Adds(sums, sums, 1.e-6f, 16);
        vb();
        Sqrt(sums, sums, 16);
        vb();
        Brcb(broadcast, sums, 2, BrcbRepeatParams{1, 8});
        vb();
        for (int j = 0; j < K; j += 64)
            Div(x[j], x[j], broadcast, Mask, n, BinaryRepeatParams{1, 1, 0, K / 8, K / 8, 1});
        vb();
    }
    AI static void activatePanel(F x, int count, float numerator)
    {
        Muls(x, x, -1.f, count);
        Duplicate(f(176), numerator, count);
        vb();
        Exp(x, x, count);
        vb();
        Adds(x, x, 1.f, count);
        vb();
        Div(x, f(176), x, count);
        vb();
    }
    AI static void prepare(int delta, GM_ADDR scratch, GM_ADDR q, GM_ADDR k, GM_ADDR g, GM_ADDR b, uint64_t off, int n,
                           int h, float alpha, float bound, uint32_t flags)
    {
        F lhs = f(48 - Lhs / 256), rhs = f(48), kt = f(88), p = f(96), key = f(104), temp = f(112), bias = f(158);
        DataCopy(p, gm<float>(g)[off], DataCopyParams{(uint16_t)n, K / 8, (uint16_t)(K / 8 * (h - 1)), 0});
        rows(bf(120), q, off, n, h * K, K);
        rows(bf(124), k, off, n, h * K, K);
        rows(bf(128), b, off, n, h * K, K);
        barrier();
        int m = n * K;
        for (int i = 0; i < K; i += 64)
            Add(p[i], p[i], bias[i], Mask, n, BinaryRepeatParams{1, 1, 1, K / 8, K / 8, 0});
        Cast(lhs, bf(120), RoundMode::CAST_NONE, m);
        Cast(key, bf(124), RoundMode::CAST_NONE, m);
        Cast(lhs[16 * K], bf(128), RoundMode::CAST_NONE, m);
        Duplicate(temp, bound, m);
        vb();
        if (flags & Gdn2Forward::BWSigmoid)
            activatePanel(lhs[16 * K], m, (flags & Gdn2Forward::NegativeEigenvalue) ? 2.f : 1.f);
        if (flags & Gdn2Forward::Normalize) {
            normalizePanel(lhs, n);
            normalizePanel(key, n);
        }
        Muls(p, p, -alpha, m);
        Mul(lhs[16 * K], lhs[16 * K], key, m);
        vb();
        Exp(p, p, m);
        vb();
        Adds(p, p, 1.f, m);
        vb();
        Div(p, temp, p, m);
        vb();
        for (int j = 1; j < n; ++j) {
            Add(p[j * K], p[j * K], p[(j - 1) * K], K);
            vb();
        }
        F center = p[(n > 8 ? 7 : n - 1) * K], last = p[(n - 1) * K];
        for (int i = 0; i < K; i += 64) {
            Sub(temp[i], p[i], center[i], Mask, n, BinaryRepeatParams{1, 1, 1, K / 8, K / 8, 0});
            Sub(kt[i], last[i], p[i], Mask, n, BinaryRepeatParams{1, 1, 1, K / 8, 0, K / 8});
        }
        F gamma = f(159), mid = f(159)[128];
        Exp(gamma, last, K);
        Exp(mid, center, K);
        vb();
        Muls(p, temp, -1.f, m);
        vb();
        Exp(temp, temp, m);
        Exp(kt, kt, m);
        if (delta >= 0)
            finishUpdate(delta, scratch);
        rowMul(rhs, f(0), mid, L);
        vb();
        Exp(p, p, m);
        Mul(lhs, lhs, temp, m);
        Mul(lhs[16 * K], lhs[16 * K], temp, m);
        Mul(kt, kt, key, m);
        vb();
        Mul(rhs[State], key, p, m);
        vb();
    }
    // Each coefficient expands to one block, then repeats along V.
    AI static void solve(int n, float scale)
    {
        F score = f(136), y = f(146), o = f(150), coeff = f(160);
        DataCopy(o, score, DataCopyParams{(uint16_t)n, L / 8, 2, 0});
        DataCopy(f(154), score[16 * N], DataCopyParams{(uint16_t)n, L / 8, 2, 0});
        for (int i = 0; i < 16; ++i) {
            Brcb(coeff[i * 128], score[i * N + L], 2, BrcbRepeatParams{1, 8});
            Brcb(coeff[2048 + i * 128], score[16 * N + i * N + L], 2, BrcbRepeatParams{1, 8});
        }
        vb();
        Sub(y, y, f(154), n * L);
        Muls(coeff[2048], coeff[2048], -1.f, 2048);
        vb();
        for (int j = 0; j < n; ++j) {
            if (j + 1 < n)
                MulAddDst(y[(j + 1) * L], coeff[2048 + (j + 1) * 128 + j * 8], y[j * L], L, n - j - 1,
                          BinaryRepeatParams{1, 0, 1, L / 8, 16, 0});
            MulAddDst(o[j * L], coeff[j * 128 + j * 8], y[j * L], L, n - j, BinaryRepeatParams{1, 0, 1, L / 8, 16, 0});
            vb();
        }
        Muls(o, o, scale, n * L);
        vb();
        Cast(bf(120), o, RoundMode::CAST_RINT, n * L);
        if (n < 16) {
            Duplicate(y[n * L], 0.f, (16 - n) * L);
            Duplicate(f(88)[n * K], 0.f, (16 - n) * K);
        }
    }
#endif
    AI static void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR w, GM_ADDR al, GM_ADDR bias,
                       GM_ADDR cu, GM_ADDR out, GM_ADDR ht, GM_ADDR hs, GM_ADDR initial, GM_ADDR scratch, uint32_t seq,
                       uint32_t len, uint32_t h, uint32_t groups, float scale, float bound, uint32_t flags,
                       uint32_t chunkSize)
    {
#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#ifdef __DAV_C220_VEC__
        int id = GetBlockIdx() / GetSubBlockNum(), lane = GetSubBlockIdx();
        auto box = gm<float>(scratch)[id * 51200 + lane * 17408];
#else
        int id = GetBlockIdx();
        SetHF32Mode(false);
#endif
        for (uint64_t job = id; job < uint64_t(seq) * h * Stripes; job += groups) {
            uint32_t task = job / Stripes;
#ifdef __DAV_C220_VEC__
            uint32_t col = (job % Stripes) * V + lane * L;
            bool active = col < Width;
#endif
            int s = task / h, head = task % h;
            uint64_t start = cu ? gm<int64_t>(cu).GetValue(s) : uint64_t(s) * len;
            uint64_t end = cu ? gm<int64_t>(cu).GetValue(s + 1) : start + len;
#ifdef __DAV_C220_VEC__
            uint64_t chunk = uint64_t(s) * ((uint64_t(len) + chunkSize - 1) / chunkSize);
            if (hs && cu) {
                chunk = 0;
                for (int z = 0; z < s; ++z)
                    chunk +=
                        (gm<int64_t>(cu).GetValue(z + 1) - gm<int64_t>(cu).GetValue(z) + chunkSize - 1) / chunkSize;
            }
            if (active && (flags & Gdn2Forward::HasInitialState))
                DataCopy(f(0), gm<float>(initial)[(uint64_t(task) * Width + col) * K], State);
            else
                Duplicate(f(0), 0.f, State);
            if (flags & Gdn2Forward::HasDtBias)
                DataCopy(f(158), gm<float>(bias)[head * K], K);
            else
                Duplicate(f(158), 0.f, K);
            float logAlpha = (flags & Gdn2Forward::HasALog) ? gm<float>(al).GetValue(head) : 0.f;
            Duplicate(f(159), logAlpha > 88.f ? 88.f : logAlpha, 8);
            vb();
            Exp(f(159), f(159), 8);
            barrier();
            float alpha = f(159).GetValue(0);
#endif
            for (uint64_t t = start; t < end; t += 16) {
#ifdef __DAV_C220_VEC__
                if (active && hs && (t - start) % chunkSize == 0) {
                    uint64_t base = ((chunk++ * h + head) * Width + col) * K;
                    if (flags & Gdn2Forward::TrainingCache) {
                        barrier();
                        DataCopy(gm<float>(hs)[base], f(0), State);
                    } else {
                        Cast(bf(160), f(0), RoundMode::CAST_RINT, State);
                        barrier();
                        DataCopy(gm<bfloat16_t>(hs)[base], bf(160), State);
                    }
                    barrier();
                }
                int n = end - t < 16 ? end - t : 16;
                uint64_t offset = (t * h + head) * K;
                uint64_t valueOffset = (t * h + head) * Width + col;
                prepare(t == start || hs ? -1 : id * 51200 + 34816 + lane * State, scratch, q, k, g, b, offset, n, h,
                        alpha, bound, flags);
                barrier();
                if (lane == 0)
                    DataCopy(box, f(48 - Lhs / 256), Score);
                else
                    DataCopy(box[Lhs], f(48), Rhs);
                CrossCoreSetFlag<2, PIPE_MTE3>(0);
                rowMul(f(0), f(0), f(159), L);
                if (active) {
                    rows(bf(132), v, valueOffset, n, h * Width, L);
                    rows(bf(134), w, valueOffset, n, h * Width, L);
                } else {
                    Duplicate(bf(132).ReinterpretCast<uint16_t>(), uint16_t(0), n * L);
                    Duplicate(bf(134).ReinterpretCast<uint16_t>(), uint16_t(0), n * L);
                }
                barrier();
                Cast(f(146), bf(132), RoundMode::CAST_NONE, n * L);
                Cast(f(150), bf(134), RoundMode::CAST_NONE, n * L);
                vb();
                if (flags & Gdn2Forward::BWSigmoid)
                    activatePanel(f(150), n * L, 1.f);
                Mul(f(146), f(146), f(150), n * L);
                barrier();
                CrossCoreWaitFlag<2, PIPE_MTE2>(1);
                DataCopy(f(136), box[Score], 32 * N);
                barrier();
                solve(n, scale);
                barrier();
                DataCopy(box, f(146), L * 16);
                if (lane == 0)
                    DataCopy(box[1024], f(88), K * 16);
                CrossCoreSetFlag<2, PIPE_MTE3>(2);
                if (active)
                    DataCopy(gm<bfloat16_t>(out)[valueOffset], bf(120),
                             DataCopyParams{(uint16_t)n, L / 16, 0, (uint16_t)(h * (Width / 16) - L / 16)});
                // The next panel can prepare all decay factors while Cube updates S.
                barrier();
                if (hs || t + 16 >= end)
                    finishUpdate(id * 51200 + 34816 + lane * State, scratch);
#else
                CrossCoreWaitFlag<2, PIPE_MTE2>(0);
                project(gm<float>(scratch)[id * 51200]);
                CrossCoreSetFlag<2, PIPE_FIX>(1);
                CrossCoreWaitFlag<2, PIPE_MTE2>(2);
                update(gm<float>(scratch)[id * 51200]);
                CrossCoreSetFlag<2, PIPE_FIX>(3);
#endif
            }
#ifdef __DAV_C220_VEC__
            if (active && ht) {
                DataCopy(gm<float>(ht)[(uint64_t(task) * Width + col) * K], f(0), State);
                barrier();
            }
#endif
        }
#endif
    }
};
#undef AI
