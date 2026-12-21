// SPDX-License-Identifier: BSD-3-Clause
#include "acl/acl.h"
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
AI void stamp(GM_ADDR p, int id, int r, int lane, int engine, int slot)
{
#ifdef GDN2_TRACE
    if (id == 0 && r < 256) {
        PipeBarrier<PIPE_ALL>();
        reinterpret_cast<volatile __gm__ int64_t *>(p)[8 * (4 * r + 2 * lane + engine) + slot] = GetSystemCycle();
    }
#endif
}
#ifdef __DAV_C220_CUBE__
// Same Q and b*K for both 64-column value shards. Stream the second
// RHS into a distinct L1 region and reuse A in L0 across the two products.
AI void project(GlobalTensor<float> box, GM_ADDR tr, int id, int r)
{
    LocalTensor<float> l(TPosition::A1, 0, 4096), u(TPosition::B1, 16384, 20480);
    LocalTensor<float> a(TPosition::A2, 0, 4096), b(TPosition::B2, 0, 10240), c(TPosition::CO1, 0, 2560);
    stamp(tr, id, r, 0, 0, 0);
    Nd2NzParams nd{};
    nd.ndNum = 1;
    nd.nValue = 32;
    nd.dValue = 128;
    nd.srcDValue = 128;
    nd.dstNzC0Stride = 32;
    nd.dstNzNStride = 1;
    DataCopy(l, box, nd);
    nd.nValue = 80;
    nd.dstNzC0Stride = 80;
    DataCopy(u, box[4096], nd);
    DataCopy(u[10240], box[17408 + 4096], nd);
    PipeBarrier<PIPE_ALL>();
    stamp(tr, id, r, 0, 0, 1);
    LoadData2DParams ld{};
    ld.repeatTimes = 16;
    ld.srcStride = 2;
    LoadData(a, l, ld);
    LoadData(a[2048], l[128], ld);
    ld.repeatTimes = 80;
    ld.srcStride = 1;
    for (int lane = 0; lane < 2; ++lane) {
        if (lane) {
            stamp(tr, id, r, 1, 0, 0);
            stamp(tr, id, r, 1, 0, 1);
        }
        LoadData(b, u[lane * 10240], ld);
        PipeBarrier<PIPE_ALL>();
        stamp(tr, id, r, lane, 0, 2);
        MmadParams mm{};
        mm.m = 32;
        mm.n = 80;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        Mmad(c, a, b, mm);
        PipeBarrier<PIPE_ALL>();
        FixpipeParamsV220 fp(80, 32, 32, 80, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(box[lane * 17408 + 14336], c, fp);
        PipeBarrier<PIPE_ALL>();
        stamp(tr, id, r, lane, 0, 3);
    }
}

// Construct Y^T (128 x 16) directly in L0A from two independent ND
// value shards. One FP32 MMAD handles the full rank-16 state increment.
AI void update(GlobalTensor<float> box)
{
    LocalTensor<float> y(TPosition::A1, 0, 2048), kt(TPosition::B1, 8192, 2048);
    LocalTensor<float> a(TPosition::A2, 0, 2048), b(TPosition::B2, 0, 2048), c(TPosition::CO1, 0, 16384);
    Nd2NzParams nd{};
    nd.ndNum = 1;
    nd.nValue = 16;
    nd.dValue = 64;
    nd.srcDValue = 64;
    nd.dstNzC0Stride = 16;
    nd.dstNzNStride = 1;
    DataCopy(y, box, nd);
    DataCopy(y[1024], box[17408], nd);
    nd.dValue = 128;
    nd.srcDValue = 128;
    DataCopy(kt, box[1024], nd);
    PipeBarrier<PIPE_ALL>();
    LoadData3DParamsV2<float> ld{};
    ld.l1H = 1;
    ld.l1W = 16;
    ld.channelSize = 128;
    ld.kExtension = 128;
    ld.mExtension = 16;
    ld.strideW = 1;
    ld.strideH = 1;
    ld.filterW = 1;
    ld.filterH = 1;
    ld.dilationFilterW = 1;
    ld.dilationFilterH = 1;
    ld.enTranspose = true;
    LoadData(a, y, ld);
    LoadData(b, kt, ld);
    PipeBarrier<PIPE_ALL>();
    MmadParams mm{};
    mm.m = 128;
    mm.n = 128;
    mm.k = 16;
    mm.cmatrixInitVal = true;
    Mmad(c, a, b, mm);
    PipeBarrier<PIPE_ALL>();
    FixpipeParamsV220 fp(128, 128, 128, 128, false);
    Fixpipe<float, float, CFG_ROW_MAJOR>(box[34816], c, fp);
    PipeBarrier<PIPE_ALL>();
}
#endif
#ifdef __DAV_C220_VEC__
using F = LocalTensor<float>;
using B = LocalTensor<bfloat16_t>;
AI F f(int kb)
{
    return F(TPosition::VECCALC, kb * 1024, 16384);
}
AI B bf(int kb)
{
    return B(TPosition::VECCALC, kb * 1024, 8192);
}
AI void barrier()
{
    PipeBarrier<PIPE_ALL>();
}
AI void vb()
{
    PipeBarrier<PIPE_V>();
}
AI void rows(B dest, GM_ADDR src, uint64_t off, int n, int h, int width)
{
    DataCopy(dest, gm<bfloat16_t>(src)[off],
             DataCopyParams{(uint16_t)n, (uint16_t)(width / 16), (uint16_t)(8 * h - width / 16), 0});
}
// Broadcast a 128-channel factor over a row-major matrix.
AI void rowMul(F dst, F x, F factor, int rows)
{
    for (int i = 0; i < 128; i += 64)
        Mul(dst[i], x[i], factor[i], 64, rows, BinaryRepeatParams{1, 1, 1, 16, 16, 0});
}
AI void finishUpdate(int delta, GM_ADDR scratch)
{
    CrossCoreWaitFlag<2, PIPE_MTE2>(3);
    DataCopy(f(48), gm<float>(scratch)[delta], 8192);
    barrier();
    Add(f(0), f(0), f(48), 8192);
    barrier();
}
AI void prepare(int delta, GM_ADDR scratch, GM_ADDR q, GM_ADDR k, GM_ADDR g, GM_ADDR b, uint64_t off, int n, int h,
                float alpha, float bound)
{
    F lhs = f(32), rhs = f(48), kt = f(88), p = f(96), key = f(104), temp = f(112), bias = f(158);
    DataCopy(p, gm<float>(g)[off], DataCopyParams{(uint16_t)n, 16, (uint16_t)(16 * h - 16), 0});
    rows(bf(120), q, off, n, h, 128);
    rows(bf(124), k, off, n, h, 128);
    rows(bf(128), b, off, n, h, 128);
    barrier();
    int m = n * 128;
    for (int i = 0; i < 128; i += 64)
        Add(p[i], p[i], bias[i], 64, n, BinaryRepeatParams{1, 1, 1, 16, 16, 0});
    Cast(lhs, bf(120), RoundMode::CAST_NONE, m);
    Cast(key, bf(124), RoundMode::CAST_NONE, m);
    Cast(lhs[2048], bf(128), RoundMode::CAST_NONE, m);
    Duplicate(temp, bound, m);
    vb();
    Muls(p, p, -alpha, m);
    Mul(lhs[2048], lhs[2048], key, m);
    vb();
    Exp(p, p, m);
    vb();
    Adds(p, p, 1.f, m);
    vb();
    Div(p, temp, p, m);
    vb();
    for (int j = 1; j < n; ++j) {
        Add(p[j * 128], p[j * 128], p[(j - 1) * 128], 128);
        vb();
    }
    F center = p[(n > 8 ? 7 : n - 1) * 128], last = p[(n - 1) * 128];
    for (int i = 0; i < 128; i += 64) {
        Sub(temp[i], p[i], center[i], 64, n, BinaryRepeatParams{1, 1, 1, 16, 16, 0});
        Sub(kt[i], last[i], p[i], 64, n, BinaryRepeatParams{1, 1, 1, 16, 0, 16});
    }
    F gamma = f(159), mid = f(159)[128];
    Exp(gamma, last, 128);
    Exp(mid, center, 128);
    vb();
    Muls(p, temp, -1.f, m);
    vb();
    Exp(temp, temp, m);
    Exp(kt, kt, m);
    if (delta >= 0)
        finishUpdate(delta, scratch);
    rowMul(rhs, f(0), mid, 64);
    vb();
    Exp(p, p, m);
    Mul(lhs, lhs, temp, m);
    Mul(lhs[2048], lhs[2048], temp, m);
    Mul(kt, kt, key, m);
    vb();
    Mul(rhs[8192], key, p, m);
    vb();
}
// Each coefficient expands to one block, then repeats along V.
AI void solve(int n, float scale)
{
    F score = f(136), y = f(146), o = f(150), coeff = f(160);
    DataCopy(o, score, DataCopyParams{(uint16_t)n, 8, 2, 0});
    DataCopy(f(154), score[1280], DataCopyParams{(uint16_t)n, 8, 2, 0});
    for (int i = 0; i < 16; ++i) {
        Brcb(coeff[i * 128], score[i * 80 + 64], 2, BrcbRepeatParams{1, 8});
        Brcb(coeff[2048 + i * 128], score[1280 + i * 80 + 64], 2, BrcbRepeatParams{1, 8});
    }
    vb();
    Sub(y, y, f(154), n * 64);
    Muls(coeff[2048], coeff[2048], -1.f, 2048);
    vb();
    for (int j = 0; j < n; ++j) {
        if (j + 1 < n)
            MulAddDst(y[(j + 1) * 64], coeff[2048 + (j + 1) * 128 + j * 8], y[j * 64], 64, n - j - 1,
                      BinaryRepeatParams{1, 0, 1, 8, 16, 0});
        MulAddDst(o[j * 64], coeff[j * 128 + j * 8], y[j * 64], 64, n - j, BinaryRepeatParams{1, 0, 1, 8, 16, 0});
        vb();
    }
    Muls(o, o, scale, n * 64);
    vb();
    Cast(bf(120), o, RoundMode::CAST_RINT, n * 64);
    if (n < 16) {
        Duplicate(y[n * 64], 0.f, (16 - n) * 64);
        Duplicate(f(88)[n * 128], 0.f, (16 - n) * 128);
    }
}
#endif
extern "C" __global__ __aicore__ void gdn2_a3(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR b, GM_ADDR w,
                                              GM_ADDR al, GM_ADDR bias, GM_ADDR cu, GM_ADDR out, GM_ADDR ht, GM_ADDR hs,
                                              GM_ADDR tr, GM_ADDR scratch, uint32_t seq, uint32_t len, uint32_t h,
                                              uint32_t groups, float scale, float bound)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#ifdef __DAV_C220_VEC__
    int id = GetBlockIdx() / GetSubBlockNum(), lane = GetSubBlockIdx(), col = lane * 64;
    auto box = gm<float>(scratch)[id * 51200 + lane * 17408];
#else
    int id = GetBlockIdx();
    SetHF32Mode(false);
#endif
    int r = 0;
    for (uint32_t task = id; task < seq * h; task += groups) {
        int s = task / h, head = task % h;
        uint64_t start = cu ? gm<int64_t>(cu).GetValue(s) : uint64_t(s) * len;
        uint64_t end = cu ? gm<int64_t>(cu).GetValue(s + 1) : start + len;
#ifdef __DAV_C220_VEC__
        uint64_t chunk = s * ((len + 63) / 64);
        if (hs && cu) {
            chunk = 0;
            for (int z = 0; z < s; ++z)
                chunk += (gm<int64_t>(cu).GetValue(z + 1) - gm<int64_t>(cu).GetValue(z) + 63) / 64;
        }
        Duplicate(f(0), 0.f, 8192);
        DataCopy(f(158), gm<float>(bias)[head * 128], 128);
        Duplicate(f(159), gm<float>(al).GetValue(head), 8);
        vb();
        Exp(f(159), f(159), 8);
        barrier();
        float alpha = f(159).GetValue(0);
#endif
        for (uint64_t t = start; t < end; t += 16, ++r) {
#ifdef __DAV_C220_VEC__
            if (hs && (t - start) % 64 == 0) {
                Cast(bf(160), f(0), RoundMode::CAST_RINT, 8192);
                barrier();
                DataCopy(gm<bfloat16_t>(hs)[((chunk++ * h + head) * 128 + col) * 128], bf(160), 8192);
                barrier();
            }
            int n = end - t < 16 ? end - t : 16;
            uint64_t offset = (t * h + head) * 128;
            stamp(tr, id, r, lane, 1, 0);
            prepare(t == start || hs ? -1 : id * 51200 + 34816 + lane * 8192, scratch, q, k, g, b, offset, n, h, alpha,
                    bound);
            barrier();
            if (lane == 0)
                DataCopy(box, f(32), 14336);
            else
                DataCopy(box[4096], f(48), 10240);
            CrossCoreSetFlag<2, PIPE_MTE3>(0);
            stamp(tr, id, r, lane, 1, 1);
            rowMul(f(0), f(0), f(159), 64);
            rows(bf(132), v, offset + col, n, h, 64);
            rows(bf(134), w, offset + col, n, h, 64);
            barrier();
            stamp(tr, id, r, lane, 1, 2);
            Cast(f(146), bf(132), RoundMode::CAST_NONE, n * 64);
            Cast(f(150), bf(134), RoundMode::CAST_NONE, n * 64);
            vb();
            Mul(f(146), f(146), f(150), n * 64);
            barrier();
            stamp(tr, id, r, lane, 1, 3);
            CrossCoreWaitFlag<2, PIPE_MTE2>(1);
            DataCopy(f(136), box[14336], 2560);
            barrier();
            solve(n, scale);
            barrier();
            DataCopy(box, f(146), 1024);
            if (lane == 0)
                DataCopy(box[1024], f(88), 2048);
            CrossCoreSetFlag<2, PIPE_MTE3>(2);
            DataCopy(gm<bfloat16_t>(out)[offset + col], bf(120),
                     DataCopyParams{(uint16_t)n, 4, 0, (uint16_t)(h * 8 - 4)});
            // The next panel can prepare all decay factors while Cube updates S.
            barrier();
            if (hs || t + 16 >= end)
                finishUpdate(id * 51200 + 34816 + lane * 8192, scratch);
#else
            CrossCoreWaitFlag<2, PIPE_MTE2>(0);
            project(gm<float>(scratch)[id * 51200], tr, id, r);
            CrossCoreSetFlag<2, PIPE_FIX>(1);
            CrossCoreWaitFlag<2, PIPE_MTE2>(2);
            update(gm<float>(scratch)[id * 51200]);
            CrossCoreSetFlag<2, PIPE_FIX>(3);
#endif
        }
#ifdef __DAV_C220_VEC__
        if (ht) {
            DataCopy(gm<float>(ht)[(uint64_t(task) * 128 + col) * 128], f(0), 8192);
            barrier();
        }
#endif
    }
#endif
}
extern "C" void launch(void *stream, uint8_t **a, uint32_t n, uint32_t s, uint32_t h, float scale, float lower)
{
    uint32_t groups = n * h < 24 ? n * h : 24;
    gdn2_a3<<<groups, nullptr, stream>>>(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11],
                                         a[12], a[13], n, s, h, groups, scale, lower);
}
