// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "contract.h"
#include "../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/matrix_stages.h"
#include "../../chunk_kda_bwd_finalize/op_kernel/arch22/pipeline64/finalize_pair.h"

namespace KDA::Arch22::Fused32::BackwardPipeline {
using namespace KDA::Arch22::Pipeline64;

class IO {
    using F = AscendC::LocalTensor<float>;
    F scratch_;
public:
    __aicore__ inline void Init(F scratch) { scratch_ = scratch; }
    template <class T>
    __aicore__ inline void Copy(Matrix dst, Matrix src, uint32_t rows, uint32_t width, bool zero = false) {
        using namespace AscendC;
        const uint32_t lane = GetSubBlockIdx();
        auto x = scratch_;
        auto raw = scratch_[2048].ReinterpretCast<T>();
        GlobalTensor<float> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst.address));
        output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if (zero && dst.rowStride == width && dst.colStride == 1) {
            const uint64_t total = uint64_t(rows) * width;
            const uint64_t half = ((total + 1) / 2 + 7) / 8 * 8;
            const uint64_t begin = uint64_t(lane) * half;
            const uint64_t count = total > begin ? (total - begin < half ? total - begin : half) : 0;
            for (uint64_t offset = 0; offset < count; offset += 8192) {
                const uint32_t n = count - offset < 8192 ? uint32_t(count - offset) : 8192;
                Duplicate(x, 0.f, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams cp{1, n * 4, 0, 0, 0};
                DataCopyPad(output[begin + offset], x, cp);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            return;
        }
        GlobalTensor<T> input;
        if (!zero) {
            input.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(src.address));
            input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (sizeof(T) == 4) {
            if (!zero && src.colStride == 1 && dst.colStride == 1 &&
                src.rowStride == width && dst.rowStride == width) {
                const uint64_t total = uint64_t(rows) * width;
                const uint64_t half = ((total + 1) / 2 + 7) / 8 * 8;
                const uint64_t begin = uint64_t(lane) * half;
                const uint64_t count = total > begin ? (total - begin < half ? total - begin : half) : 0;
                for (uint64_t offset = 0; offset < count; offset += 8192) {
                    const uint32_t n = count - offset < 8192 ? uint32_t(count - offset) : 8192;
                    DataCopyExtParams cp{1, n * 4, 0, 0, 0};
                    DataCopyPadExtParams<T> pad{true, 0, 0, T(0)};
                    DataCopyPad(x.ReinterpretCast<T>(), input[begin + offset], cp, pad);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    DataCopyPad(output[begin + offset], x, cp);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                return;
            }
        }
        for (uint32_t row = 0; row < rows; row += 32) {
            const uint32_t nr = rows - row < 32 ? rows - row : 32;
            for (uint32_t col = lane * 32; col < width; col += 64) {
                const uint32_t n = width - col < 32 ? width - col : 32;
                if (zero) Duplicate(x, 0.f, nr * 32);
                else {
                    constexpr uint32_t block = 32 / sizeof(T);
                    const uint32_t aligned = (n + block - 1) / block * block;
                    DataCopyExtParams cp{uint16_t(nr), uint32_t(n * sizeof(T)),
                        uint32_t((src.rowStride - n) * sizeof(T)), (32 - aligned) / block, 0};
                    DataCopyPadExtParams<T> pad{true, 0, uint8_t(aligned - n), T(0)};
                    DataCopyPad(raw, input[uint64_t(row) * src.rowStride + col], cp, pad);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if constexpr (sizeof(T) == 4) Adds(x, scratch_[2048], 0.f, nr * 32);
                    else Cast(x, raw, RoundMode::CAST_NONE, nr * 32);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams wr{uint16_t(nr), n * 4, (32 - Pad8(n)) / 8, (dst.rowStride - n) * 4, 0};
                DataCopyPad(output[uint64_t(row) * dst.rowStride + col], x, wr);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
    template <class T>
    __aicore__ inline void ZeroOut(uint64_t dstAddr, uint32_t rows, uint32_t width, uint32_t rowStride) {
        using namespace AscendC;
        if (!rows || !width) return;
        const uint32_t lane = GetSubBlockIdx();
        GlobalTensor<T> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dstAddr));
        out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        auto z = scratch_.ReinterpretCast<T>();
        for (uint32_t row = 0; row < rows; row += 32) {
            const uint32_t nr = rows - row < 32 ? rows - row : 32;
            for (uint32_t col = lane * 32; col < width; col += 64) {
                const uint32_t n = width - col < 32 ? width - col : 32;
                Duplicate(scratch_, 0.f, 1024);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams wr{uint16_t(nr), uint32_t(n * sizeof(T)), 0, uint32_t((rowStride - n) * sizeof(T)), 0};
                DataCopyPad(out[uint64_t(row) * rowStride + col], z, wr);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
    __aicore__ inline void Accumulate(uint64_t dst, uint64_t src, uint32_t width) {
        using namespace AscendC;
        GlobalTensor<float> a, b;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst));
        b.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src));
        a.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        b.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        for (uint32_t col = GetSubBlockIdx() * 32; col < width; col += 64) {
            const uint32_t n = width - col < 32 ? width - col : 32;
            DataCopyExtParams cp{1, n * 4, 0, 0, 0};
            DataCopyPadExtParams<float> pad{true, 0, 0, 0.f};
            DataCopyPad(scratch_, a[col], cp, pad);
            DataCopyPad(scratch_[256], b[col], cp, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Add(scratch_, scratch_, scratch_[256], n);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(a[col], scratch_, cp);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
};

class WideStateMerge {
    using F = AscendC::LocalTensor<float>;
    F s_;
    __aicore__ inline void Read(F dst, Matrix src, uint32_t row, uint32_t col, uint32_t nr, uint32_t n, uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(src.address));
        gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{uint16_t(nr), n * 4, (src.rowStride - n) * 4, (pitch - Pad8(n)) / 8, 0};
        DataCopyPadExtParams<float> pad{true, 0, uint8_t(Pad8(n) - n), 0.f};
        DataCopyPad(dst, gm[uint64_t(row) * src.rowStride + col], cp, pad);
    }
public:
    __aicore__ inline void Init(F s) { s_ = s; }
    template <bool Subtract>
    __aicore__ inline void Run(Matrix old, Matrix term, Matrix weight, Matrix out, Matrix gate,
                               uint32_t rows, uint32_t k, uint32_t v, bool vFirst, bool exp2, float scale) {
        using namespace AscendC;
        const uint32_t height = vFirst ? v : k, width = vFirst ? k : v, pitch = Pad8(width);
        auto state = s_, q = s_[8192], decay = s_[16384], bc = s_[16640];
        const uint32_t capacity = 8192 / pitch, half = (height + 1) / 2;
        const uint32_t batch = capacity < half ? capacity : half;
        GlobalTensor<float> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out.address));
        gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        for (uint32_t row = GetSubBlockIdx() * batch; row < height; row += 2 * batch) {
            const uint32_t nr = height - row < batch ? height - row : batch;
            Read(state, old, row, 0, nr, width, pitch);
            Read(q, term, row, 0, nr, width, pitch);
            const uint32_t ng = vFirst ? width : nr;
            Read(decay, gate, rows - 1, vFirst ? 0 : row, 1, ng, 256);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (exp2) { Muls(decay, decay, .6931471805599453f, Pad8(ng)); PipeBarrier<PIPE_V>(); }
            Exp(decay, decay, Pad8(ng)); PipeBarrier<PIPE_V>();
            if (!vFirst) { Brcb(bc, decay, uint8_t((nr + 7) / 8), {1, 8}); PipeBarrier<PIPE_V>(); }
            for (uint32_t col = 0; col < width; col += 64) {
                const uint32_t n = width - col < 64 ? width - col : 64;
                if (vFirst) Mul(state[col], state[col], decay[col], uint64_t(n), uint8_t(nr),
                                {1, 1, 1, uint8_t(pitch / 8), uint8_t(pitch / 8), 0});
                else Mul(state[col], state[col], bc, uint64_t(n), uint8_t(nr),
                         {1, 1, 0, uint8_t(pitch / 8), uint8_t(pitch / 8), 1});
            }
            if constexpr (Subtract) { Muls(q, q, scale, nr * pitch); }
            PipeBarrier<PIPE_V>(); Add(state, state, q, nr * pitch); PipeBarrier<PIPE_V>();
            if constexpr (Subtract) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                Read(q, weight, row, 0, nr, width, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Sub(state, state, q, nr * pitch);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams cp{uint16_t(nr), width * 4, 0, (out.rowStride - width) * 4, 0};
            DataCopyPad(gm[uint64_t(row) * out.rowStride], state, cp);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
};

struct PrepareInputs {
    Matrix aqk, vnew, grad, state;
    uint32_t rows, keys, values, scan;
    float scale;
    bool padded = false;
};
__aicore__ inline void PrepareProducts(Product (&p)[3], uint64_t base,
                                       const Saved::GroupLayout &g, const PrepareInputs &x) {
    const uint64_t record = base + g.Record(x.scan);
    const Matrix grad{record + g.record.Offset(Saved::Value::Do), g.record.paddedV, 1};
    const Matrix ds{record + g.record.Offset(Saved::Score::Ds), Saved::CHUNK_ROWS, 1};
    const Matrix dv{record + g.record.Offset(Saved::Value::Drv), g.record.paddedV, 1};
    const Matrix dq{record + g.record.Offset(Saved::Key::Dq), g.record.paddedK, 1};
    p[0] = {x.aqk.T(), grad, dv, x.rows, x.values, x.rows, Epilogue::Assign};
    p[1] = {grad, x.vnew.T(), ds, x.rows, x.rows, x.values, Epilogue::ScaleLower, x.scale};
    p[2] = {grad, x.state.T(), dq, x.rows, x.keys, x.values, Epilogue::Assign};
    if (x.padded) {
        p[0].a = {record + g.record.Offset(Saved::Score::Aqk), 32, 1};
        p[0].m = 16; p[0].k = 16;
        p[1].b = {record + g.record.Offset(Saved::Value::Vnew), g.record.paddedV, 1};
        p[1].b = p[1].b.T(); p[1].m = 16; p[1].n = 16;
        p[2].m = 16;
    }
}

struct DhuInputs {
    Matrix kg, qg, w, gate, grad, local, next, previous;
    uint32_t rows, keys, values, scan;
    float scale;
    bool exp2, vFirst;
    bool padded = false;
};
__aicore__ inline void DhuProducts(Product (&p)[3], uint64_t base,
                                   const Saved::GroupLayout &g, const DhuInputs &x) {
    const uint64_t record = base + g.Record(x.scan);
    const Matrix du{record + g.record.Offset(Saved::Value::Du), g.record.paddedV, 1};
    const Matrix term{record + g.record.Offset(Saved::State::TermQ),
                      x.vFirst ? g.record.paddedK : g.record.paddedV, 1};
    p[0] = {x.kg, x.next, du, x.rows, x.values, x.keys, Epilogue::Add, 1.f, x.local.address};
    if (x.padded) { p[0].a = {record + g.record.Offset(Saved::Key::Kg), g.record.paddedK, 1}; p[0].m = 16; }
    if (x.vFirst) {
        p[1] = {x.grad.T(), x.qg, term, x.values, x.keys, x.rows, Epilogue::Assign};
        p[2] = {du.T(), x.w, x.previous.T(), x.values, x.keys, x.rows, Epilogue::Assign};
    } else {
        p[1] = {x.qg.T(), x.grad, term, x.keys, x.values, x.rows, Epilogue::Assign};
        p[2] = {x.w.T(), du, x.previous, x.keys, x.values, x.rows, Epilogue::Assign};
    }
}

class StateUpdate {
    using F = AscendC::LocalTensor<float>;
    F scratch_;
    __aicore__ inline void Read(F dst, Matrix m, uint32_t row, uint32_t col,
                                uint32_t rows, uint32_t cols, uint32_t pitch) {
        using namespace AscendC;
        GlobalTensor<float> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(m.address));
        source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{uint16_t(rows), cols * 4, (m.rowStride - cols) * 4,
                            (pitch - Pad8(cols)) / 8, 0};
        DataCopyPadExtParams<float> pad{true, 0, uint8_t(Pad8(cols) - cols), 0.f};
        DataCopyPad(dst, source[uint64_t(row) * m.rowStride + col], cp, pad);
    }
public:
    __aicore__ inline void Init(F scratch) { scratch_ = scratch; }
    __aicore__ inline void Run(uint64_t base, const Saved::GroupLayout &g, const DhuInputs &x) {
        using namespace AscendC;
        const uint32_t lane = GetSubBlockIdx();
        auto state = scratch_, term = scratch_[1024], weight = scratch_[2048], decay = scratch_[3072];
        const Matrix next = x.vFirst ? x.next.T() : x.next;
        const Matrix previous = x.vFirst ? x.previous.T() : x.previous;
        const Matrix q{base + g.Record(x.scan) + g.record.Offset(Saved::State::TermQ),
                       x.vFirst ? g.record.paddedK : g.record.paddedV, 1};
        if (x.rows != 1) {
            WideStateMerge wide;
            wide.Init(scratch_);
            wide.Run<true>(next, q, previous, previous, x.gate, x.rows, x.keys, x.values, x.vFirst, x.exp2, x.scale);
            return;
        }
        const uint32_t height = x.vFirst ? x.values : x.keys;
        const uint32_t width = x.vFirst ? x.keys : x.values;
        GlobalTensor<float> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(previous.address));
        destination.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        for (uint32_t row = 0; row < height; row += 32) {
            const uint32_t nr = height - row < 32 ? height - row : 32;
            for (uint32_t col = lane * 32; col < width; col += 64) {
                const uint32_t nc = width - col < 32 ? width - col : 32;
                Read(state, next, row, col, nr, nc, 32);
                auto qv = scratch_[3104], wv = scratch_[3136], dov = scratch_[3168], duv = scratch_[3200];
                auto qb = scratch_[3232], wb = scratch_[3488];
                Read(qv, x.qg, 0, x.vFirst ? col : row, 1, x.vFirst ? nc : nr, 32);
                Read(wv, x.w, 0, x.vFirst ? col : row, 1, x.vFirst ? nc : nr, 32);
                Read(dov, x.grad, 0, x.vFirst ? row : col, 1, x.vFirst ? nr : nc, 32);
                const Matrix du{base + g.Record(x.scan) + g.record.Offset(Saved::Value::Du), g.record.paddedV, 1};
                Read(duv, du, 0, x.vFirst ? row : col, 1, x.vFirst ? nr : nc, 32);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Brcb(qb, x.vFirst ? dov : qv, uint8_t((nr + 7) / 8), {1, 8});
                Brcb(wb, x.vFirst ? duv : wv, uint8_t((nr + 7) / 8), {1, 8}); PipeBarrier<PIPE_V>();
                Mul(term, x.vFirst ? qv : dov, qb, uint64_t(32), uint8_t(nr), {1, 1, 0, 4, 0, 1});
                Mul(weight, x.vFirst ? wv : duv, wb, uint64_t(32), uint8_t(nr), {1, 1, 0, 4, 0, 1});
                PipeBarrier<PIPE_V>();
                Read(decay, x.gate, 0, x.vFirst ? col : row, 1, x.vFirst ? nc : nr, 32);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (x.exp2) { Muls(decay, decay, .6931471805599453f, 32); PipeBarrier<PIPE_V>(); }
                Exp(decay, decay, 32); PipeBarrier<PIPE_V>();
                if (x.vFirst) {
                    Mul(state, state, decay, uint64_t(32), uint8_t(nr), {1, 1, 1, 4, 4, 0});
                } else {
                    auto broadcast = decay[32];
                    Brcb(broadcast, decay, uint8_t((nr + 7) / 8), {1, 8}); PipeBarrier<PIPE_V>();
                    Mul(state, state, broadcast, uint64_t(32), uint8_t(nr), {1, 1, 0, 4, 4, 1});
                }
                Muls(term, term, x.scale, nr * 32); PipeBarrier<PIPE_V>();
                Add(state, state, term, nr * 32); PipeBarrier<PIPE_V>();
                Sub(state, state, weight, nr * 32);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams cp{uint16_t(nr), nc * 4, (32 - Pad8(nc)) / 8,
                                    (previous.rowStride - nc) * 4, 0};
                DataCopyPad(destination[uint64_t(row) * previous.rowStride + col], state, cp);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
};

template <class InputT>
__aicore__ inline void PrepareFactors(MatrixVector &vector, const Layout &l, uint64_t record,
    uint32_t rows, Matrix khat, Matrix gate, Matrix value, uint64_t beta, bool exp2) {
    using namespace AscendC;
    const uint32_t lane = GetSubBlockIdx();
    auto buf = vector.OperandScratch()[8192];
    auto x = buf, g = buf[2048], transfer = buf[4096], betaBroadcast = buf[6144], effectiveBeta = buf[8192];
    GlobalTensor<float> bg; bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
    bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams bc{1, rows * 4, 0, 0, 0};
    DataCopyPadExtParams<float> bp{true, 0, uint8_t(Pad8(rows) - rows), 0.0f};
    DataCopyPad(effectiveBeta, bg, bc, bp);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Brcb(betaBroadcast, effectiveBeta, uint8_t((rows + 7) / 8), {1, 8}); PipeBarrier<PIPE_V>();
    for (uint32_t which = 0; which < 2; ++which) {
        const uint32_t width = which ? l.v : l.k, stride = which ? l.vp : l.kp;
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record + (which ? l.Offset(Value::Rv) : l.Offset(Key::Rk))));
        dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        for (uint32_t tile = 0; tile < width; tile += 64) {
            const uint32_t begin = tile + lane * 32;
            const uint32_t valid = width > begin ? (width - begin < 32 ? width - begin : 32) : 0;
            if (!valid) continue;
            if (valid < 32) { Duplicate(x, 0.0f, rows * 32); Duplicate(g, 0.0f, rows * 32); }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopyPadExtParams<float> fp{true, 0, uint8_t(Pad8(valid) - valid), 0.0f};
            if (!which) {
                GlobalTensor<float> kg, gg;
                kg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(khat.address));
                gg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gate.address));
                kg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                gg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                DataCopyExtParams kc{uint16_t(rows), valid * 4, (khat.rowStride - valid) * 4, (32 - Pad8(valid)) / 8, 0};
                DataCopyPad(x, kg[begin], kc, fp);
                kc.srcStride = (gate.rowStride - valid) * 4;
                DataCopyPad(g, gg[begin], kc, fp);
            } else {
                GlobalTensor<InputT> vg; vg.SetGlobalBuffer(reinterpret_cast<__gm__ InputT *>(value.address));
                vg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                auto raw = transfer.ReinterpretCast<InputT>();
                constexpr uint32_t block = 32 / sizeof(InputT);
                const uint32_t aligned = (valid + block - 1) / block * block;
                DataCopyExtParams vc{uint16_t(rows), uint32_t(valid * sizeof(InputT)),
                    uint32_t((value.rowStride - valid) * sizeof(InputT)), uint32_t((32 - aligned) / block), 0};
                DataCopyPadExtParams<InputT> vp{true, 0, uint8_t(aligned - valid), InputT(0)};
                DataCopyPad(raw, vg[begin], vc, vp);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (!which) {
                if (exp2) { Muls(g, g, 0.6931471805599453f, rows * 32); PipeBarrier<PIPE_V>(); }
                Exp(g, g, rows * 32); PipeBarrier<PIPE_V>();
                Mul(x, x, g, rows * 32);
            } else {
                if constexpr (sizeof(InputT) == 4) Adds(x, transfer, 0.0f, rows * 32);
                else Cast(x, transfer.ReinterpretCast<InputT>(), RoundMode::CAST_NONE, rows * 32);
            }
            PipeBarrier<PIPE_V>();
            Mul(x, x, betaBroadcast, uint64_t(32), uint8_t(rows), {1, 1, 0, 4, 4, 1});
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams wr{uint16_t(rows), valid * 4, (32 - Pad8(valid)) / 8, (stride - valid) * 4, 0};
            DataCopyPad(dst[begin], x, wr);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    CrossCoreSetFlag<0x2, PIPE_MTE3>(RETIRE_READY);
    CrossCoreWaitFlag<0x2, PIPE_MTE2>(RETIRE_ACK);
}

__aicore__ inline bool SingleRowDirect(const KDA::Arch22::Pipeline64::Layout &l) {
    return l.k >= 16 && l.v >= 16 && l.k % 8 == 0 && l.v % 8 == 0;
}
__aicore__ inline void PrepareSingleRow(MatrixVector &vector,
    const KDA::Arch22::Pipeline64::Layout &l, uint64_t record,
    const KDA::Arch22::Pipeline64::FinalizeWorkInputs &x) {
    using namespace KDA::Arch22::Pipeline64;
    IO io; io.Init(vector.OperandScratch());
    const Matrix du{record + l.Offset(Value::Rv), l.vp, 1}, vn{record + l.Offset(Value::Do), l.vp, 1};
    io.Copy<float>({du.address + l.vp * 4, l.vp, 1}, {}, 15, l.v, true);
    io.Copy<float>({vn.address + l.vp * 4, l.vp, 1}, {}, 15, l.v, true);
    io.Copy<float>(du, x.products.du, 1, l.v);
    io.Copy<float>(vn, x.products.vnew, 1, l.v);
}
__aicore__ inline Product FinalizeProduct(KDA::Arch22::Pipeline64::ProductKind kind,
    const KDA::Arch22::Pipeline64::Layout &l, uint64_t record, uint32_t rows,
    const KDA::Arch22::Pipeline64::Inputs &x) {
    using namespace KDA::Arch22::Pipeline64;
    auto p = Describe(kind, l, record, rows, x);
    if (rows == 1 && SingleRowDirect(l) && (kind == ProductKind::Dw || kind == ProductKind::Dkg)) {
        p.a = {record + l.Offset(kind == ProductKind::Dw ? Value::Rv : Value::Do), l.vp, 1};
        p.m = 16;
    }
    return p;
}
__aicore__ inline void SingleRowScore(AscendC::LocalTensor<float> scratch,
    const KDA::Arch22::Pipeline64::Layout &l, uint64_t record,
    const KDA::Arch22::Pipeline64::FinalizeWorkInputs &x) {
    using namespace AscendC;
    using namespace KDA::Arch22::Pipeline64;
    auto q = scratch, k = scratch[32], dq = scratch[64], dk = scratch[96], scalar = scratch[128];
    GlobalTensor<float> ds; ds.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.ds.address));
    ds.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams one{1, 4, 0, 0, 0};
    DataCopyPadExtParams<float> padding{true, 0, 0, 0.f};
    DataCopyPad(scalar, ds, one, padding);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const float scale = scalar.GetValue(0);
    GlobalTensor<float> qg, kg, oq, ok;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.direct.q.address));
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x.direct.k.address));
    oq.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record + l.Offset(Key::Dq)));
    ok.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record + l.Offset(Key::Dk)));
    qg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    kg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    oq.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    ok.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    for (uint32_t col = GetSubBlockIdx() * 32; col < l.k; col += 64) {
        const uint32_t n = l.k - col < 32 ? l.k - col : 32;
        DataCopyExtParams cp{1, n * 4, 0, 0, 0};
        DataCopyPad(q, qg[col], cp, padding); DataCopyPad(k, kg[col], cp, padding);
        DataCopyPad(dq, oq[col], cp, padding); DataCopyPad(dk, ok[col], cp, padding);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Muls(q, q, scale, n); Muls(k, k, scale, n); PipeBarrier<PIPE_V>();
        Add(dq, dq, k, n); Add(dk, dk, q, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(oq[col], dq, cp); DataCopyPad(ok[col], dk, cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
