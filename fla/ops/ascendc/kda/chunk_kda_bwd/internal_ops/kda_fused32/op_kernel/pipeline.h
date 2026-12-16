// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "stages.h"
#include "../../chunk_kda_bwd_finalize/op_kernel/arch22/bwd_general_math.h"

namespace KDA::Arch22::Fused32::BackwardPipeline {
template <class Buffers>
struct Views {
    Buffers b;
    Config c;
    Plan plan;
    uint64_t base;
    uint32_t head;
    __aicore__ inline uint64_t Cache(uint64_t token, uint32_t width) const {
        const uint64_t batch = c.packed ? 0 : token / c.tokens, t = c.packed ? token : token % c.tokens;
        return ((batch * c.heads + head) * c.tokens + t) * width;
    }
    __aicore__ inline uint64_t Input(uint64_t token, uint32_t width, bool timeMajor) const {
        return timeMajor ? (token * c.heads + head) * width : Cache(token, width);
    }
    __aicore__ inline Matrix CacheView(GM_ADDR address, uint64_t token, uint32_t width) const {
        return {reinterpret_cast<uint64_t>(address) + Cache(token, width) * 4, width, 1};
    }
    __aicore__ inline Matrix Derived(GM_ADDR address, uint64_t token, uint32_t width, uint64_t offset) const {
        return c.recompute ? Matrix{base + offset + token * width * 4, width, 1} : CacheView(address, token, width);
    }
    __aicore__ inline Matrix State(uint32_t scan) const {
        const auto &r = plan.records.record;
        return {base + plan.records.Record(scan) + r.Offset(Saved::State::Dnext),
                c.stateVFirst ? 1U : r.paddedV, c.stateVFirst ? r.paddedK : 1U};
    }
    __aicore__ inline Matrix H(const Saved::Chunk &x) const {
        if (c.recompute) return {base + plan.tape + x.globalChunk * plan.records.record.stateBytes,
                                 c.stateVFirst ? 1U : plan.records.record.paddedV,
                                 c.stateVFirst ? plan.records.record.paddedK : 1U};
        return {reinterpret_cast<uint64_t>(b.h) + (x.globalChunk * c.heads + head) * c.keys * c.values * 4,
                c.stateVFirst ? 1U : c.values, c.stateVFirst ? c.keys : 1U};
    }
    template <class DataT>
    __aicore__ inline PrepareInputs Prepare(const Saved::Chunk &x) const {
        return {CacheView(b.aqk, x.token, 32), Derived(b.vn, x.token, c.values, plan.rebuildVn),
                {reinterpret_cast<uint64_t>(b.dO) + Input(x.token, c.values, true) * sizeof(DataT), c.heads * c.values, 1},
                H(x), x.rows, c.keys, c.values, x.scan, c.scale, PaddedSingle(x.rows, c.keys, c.values)};
    }
    __aicore__ inline DhuInputs Dhu(const Saved::Chunk &x, uint32_t count) const {
        const auto &r = plan.records.record;
        const uint64_t record = base + plan.records.Record(x.scan);
        Matrix prev{base + plan.terminal, c.stateVFirst ? 1U : r.paddedV, c.stateVFirst ? r.paddedK : 1U};
        if (x.scan + 1 < count) prev = State(x.scan + 1);
        return {Derived(b.kg, x.token, c.keys, plan.rebuildKg),
                Derived(b.qg, x.token, c.keys, plan.rebuildQg),
                Derived(b.w, x.token, c.keys, plan.rebuildW),
                Derived(b.G, x.token, c.keys, plan.rebuildG),
                {record + r.Offset(Saved::Value::Do), r.paddedV, 1},
                {record + r.Offset(Saved::Value::Drv), r.paddedV, 1},
                State(x.scan), prev, x.rows, c.keys, c.values, x.scan,
                c.scale, bool(c.useExp2), bool(c.stateVFirst), PaddedSingle(x.rows, c.keys, c.values)};
    }
    static __aicore__ inline bool PaddedSingle(uint32_t rows, uint32_t k, uint32_t v) {
        return rows == 1 && k >= 16 && v >= 16 && k % 8 == 0 && v % 8 == 0;
    }
    template <class DataT, class GateT, class BetaT>
    __aicore__ inline FinalizeWorkInputs Finalize(const Saved::Chunk &x) const {
        const auto &r = plan.records.record;
        const uint64_t record = base + plan.records.Record(x.scan);
        const Matrix q{record + r.Offset(Saved::Key::Qhat), r.paddedK, 1};
        const Matrix k{record + r.Offset(Saved::Key::Khat), r.paddedK, 1};
        const Matrix g = Derived(b.G, x.token, c.keys, plan.rebuildG);
        const Matrix beta{record + r.small, 32, 1};
        const Matrix value{reinterpret_cast<uint64_t>(b.v) + Input(x.token, c.values, c.timeMajor) * sizeof(DataT),
                           c.timeMajor ? c.heads * c.values : c.values, 1};
        const Matrix du{record + r.Offset(Saved::Value::Du), r.paddedV, 1};
        const Matrix vn = Derived(b.vn, x.token, c.values, plan.rebuildVn);
        const Matrix ds{record + r.Offset(Saved::Score::Ds), 32, 1};
        const Matrix dv{reinterpret_cast<uint64_t>(b.dv) + Input(x.token, c.values, c.timeMajor) * sizeof(DataT),
                        c.timeMajor ? c.heads * c.values : c.values, 1};
        KDA::Arch22::Pipeline64::Inputs p{du, H(x), State(x.scan), vn, CacheView(b.akk, x.token, 32)};
        ContributionInputs d{q, k, g, {record + r.Offset(Saved::Key::Dq), r.paddedK, 1},
                             value, H(x), State(x.scan), dv,
                             record + r.small, base + plan.betaPartial, x.rows, c.scale,
                             c.useExp2 ? .6931471805599453f : 1.f};
        TailInputs t{q, k, g,
                     b.g ? Matrix{reinterpret_cast<uint64_t>(b.g) + Input(x.token, c.keys, c.gateTimeMajor) * sizeof(GateT),
                                  c.gateTimeMajor ? c.heads * c.keys : c.keys, 1} : Matrix{},
                     beta,
                     b.qr ? CacheView(b.qr, x.token, 1) : Matrix{},
                     b.kr ? CacheView(b.kr, x.token, 1) : Matrix{},
                     {reinterpret_cast<uint64_t>(b.dq) + Input(x.token, c.keys, c.timeMajor) * sizeof(DataT),
                      c.timeMajor ? c.heads * c.keys : c.keys, 1},
                     {reinterpret_cast<uint64_t>(b.dk) + Input(x.token, c.keys, c.timeMajor) * sizeof(DataT),
                      c.timeMajor ? c.heads * c.keys : c.keys, 1},
                     {reinterpret_cast<uint64_t>(b.dg) + Input(x.token, c.keys, c.gateTimeMajor) * sizeof(GateT),
                      c.gateTimeMajor ? c.heads * c.keys : c.keys, 1},
                     {reinterpret_cast<uint64_t>(b.db) + Input(x.token, 1, c.betaTimeMajor) * sizeof(BetaT),
                      c.betaTimeMajor ? c.heads : 1, 1},
                     b.bias ? reinterpret_cast<uint64_t>(b.bias) + uint64_t(head) * c.keys * 4 : 0,
                     b.aLog ? reinterpret_cast<uint64_t>(b.aLog) + head * 4 : 0,
                     base + plan.betaPartial, base + plan.exchange, base + plan.parameter,
                     x.rows, c.normalize, c.gateMode, c.betaMode, c.useExp2, c.lowerBound};
        return {p, d, t, ds};
    }
};

template <class DataT, class BetaT, class B>
struct LoadChunk {
    AscendC::LocalTensor<float> scratch;
    Views<B> v;
    Saved::Chunk x;
    bool factorsOnly = false;
    __aicore__ inline void operator()() const {
        IO io; io.Init(scratch);
        const auto &c = v.c; const auto &r = v.plan.records.record;
        const uint64_t record = v.base + v.plan.records.Record(x.scan);
        if (!factorsOnly) {
            io.Copy<DataT>({record + r.Offset(Saved::Value::Do), r.paddedV, 1},
                           {reinterpret_cast<uint64_t>(v.b.dO) + v.Input(x.token, c.values, true) * sizeof(DataT),
                            c.heads * c.values, 1}, x.rows, c.values);
            if (Views<B>::PaddedSingle(x.rows, c.keys, c.values)) {
                io.Copy<float>({record + r.Offset(Saved::Value::Do) + r.paddedV * 4, r.paddedV, 1}, {}, 15, c.values, true);
                io.Copy<float>({record + r.Offset(Saved::Value::Vnew) + r.paddedV * 4, r.paddedV, 1}, {}, 15, c.values, true);
                io.Copy<float>({record + r.Offset(Saved::Value::Vnew), r.paddedV, 1},
                               v.Derived(v.b.vn, x.token, c.values, v.plan.rebuildVn), 1, c.values);
                io.Copy<float>({record + r.Offset(Saved::Score::Aqk), 32, 1}, {}, 16, 16, true);
                io.Copy<float>({record + r.Offset(Saved::Score::Aqk), 32, 1}, v.CacheView(v.b.aqk, x.token, 32), 1, 1);
                io.Copy<float>({record + r.Offset(Saved::Key::Kg) + r.paddedK * 4, r.paddedK, 1}, {}, 15, c.keys, true);
                io.Copy<float>({record + r.Offset(Saved::Key::Kg), r.paddedK, 1},
                               v.Derived(v.b.kg, x.token, c.keys, v.plan.rebuildKg), 1, c.keys);
            }
            io.Copy<float>({record + r.Offset(Saved::Score::Ds), 32, 1}, {}, x.rows, 32, true);
        }
        if (c.normalize) {
            io.Copy<float>({record + r.Offset(Saved::Key::Qhat), r.paddedK, 1}, v.CacheView(v.b.qhat, x.token, c.keys), x.rows, c.keys);
            io.Copy<float>({record + r.Offset(Saved::Key::Khat), r.paddedK, 1}, v.CacheView(v.b.khat, x.token, c.keys), x.rows, c.keys);
        } else {
            const uint32_t stride = c.timeMajor ? c.heads * c.keys : c.keys;
            io.Copy<DataT>({record + r.Offset(Saved::Key::Qhat), r.paddedK, 1},
                           {reinterpret_cast<uint64_t>(v.b.q) + v.Input(x.token, c.keys, c.timeMajor) * sizeof(DataT), stride, 1}, x.rows, c.keys);
            io.Copy<DataT>({record + r.Offset(Saved::Key::Khat), r.paddedK, 1},
                           {reinterpret_cast<uint64_t>(v.b.k) + v.Input(x.token, c.keys, c.timeMajor) * sizeof(DataT), stride, 1}, x.rows, c.keys);
        }
        if (c.betaMode) io.Copy<float>({record + r.small, 1, 1}, v.CacheView(v.b.betaEff, x.token, 1), x.rows, 1);
        else io.Copy<BetaT>({record + r.small, 1, 1},
                            {reinterpret_cast<uint64_t>(v.b.beta) + v.Input(x.token, 1, c.betaTimeMajor) * sizeof(BetaT),
                             c.betaTimeMajor ? c.heads : 1, 1}, x.rows, 1);
    }
};

__aicore__ inline void CubeStage(Cube &cube, const Product *p, uint32_t count, uint64_t base, uint64_t bytes) {
    cube.InvalidateScratch(base, bytes);
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = 0; j < Tiles(p[i]); ++j) {
            auto t = GetTile(p[i], j);
            cube.Multiply(t.mp, t.np, Pad8(p[i].k), p[i].a.rowStride == 1, p[i].b.rowStride == 1,
                          DirectOperand(p[i]) ? &p[i] : nullptr, t.row, t.col);
        }
    }
    cube.RetireRecord();
}
__aicore__ inline void Publish() {
    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(Saved::RETIRE_READY);
    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(Saved::RETIRE_ACK);
}
__aicore__ inline Sequence Metadata(GM_ADDR data, uint32_t seq, uint32_t deviceCuMode = 0) {
    const __gm__ int64_t *p = reinterpret_cast<__gm__ int64_t *>(data);
    if (!deviceCuMode) {
        p += uint64_t(seq) * 3;
        return {p[0], p[1], p[2]};
    }
    int64_t firstChunk = 0;
    for (uint32_t k = 0; k < seq; ++k) {
        const int64_t len = p[k + 1] - p[k];
        if (len > 0) firstChunk += (len + 31) / 32;
    }
    const int64_t start = p[seq];
    const int64_t len = p[seq + 1] - start;
    return {start, len, firstChunk};
}

struct NoRebuild {
    template <class... T> __aicore__ inline void CubeSequence(T &&...) const {}
    template <class... T> __aicore__ inline void VectorSequence(T &&...) const {}
};

template <class DataT, class GateT, class BetaT, class B, class Rebuilder = NoRebuild>
__aicore__ inline void RunSaved(const B &b, const Config &c, const Plan &plan, uint32_t blocks, Rebuilder rebuild = {}) {
    using namespace AscendC;
    uint32_t block = GetBlockIdx();
    if ASCEND_IS_AIV { block /= GetSubBlockNum(); }
    GM_ADDR workspace = b.workspace + uint64_t(block) * plan.bytes;
    const uint64_t base = reinterpret_cast<uint64_t>(workspace);
    const auto &g = plan.records;
    const auto &r = g.record;
    if ASCEND_IS_AIC {
        Cube cube; cube.Init(workspace + g.inputs, workspace + g.results, 0, 0, true);
        for (uint32_t head = block; head < c.heads; head += blocks) {
            Views<B> view{b, c, plan, base, head};
            cube.RetireRecord();
            for (uint32_t s = 0; s < c.sequences; ++s) {
                const auto seq = Metadata(b.sequenceMetadata, s, c.deviceCuMode);
                const uint32_t count = Saved::ChunkCount(seq.length);
                rebuild.CubeSequence(cube, view, seq, s);
                cube.RetireRecord();
                if (count) {
                    auto x = Saved::Resolve(seq.start, seq.length, seq.firstChunk, 0);
                    cube.RetireRecord();
                    Product p[4];
                    PrepareProducts(*reinterpret_cast<Product (*)[3]>(p), base, g, view.template Prepare<DataT>(x));
                    CubeStage(cube, p, 3, base, plan.bytes);
                    for (uint32_t scan = 0; scan < count; ++scan) {
                        x = Saved::Resolve(seq.start, seq.length, seq.firstChunk, scan);
                        Product d[3]; DhuProducts(d, base, g, view.Dhu(x, count));
                        CubeStage(cube, d, 1, base, plan.bytes);
                        uint32_t n = 0;
                        if (scan + 1 < count) {
                            cube.RetireRecord();
                            auto next = Saved::Resolve(seq.start, seq.length, seq.firstChunk, scan + 1);
                            PrepareProducts(*reinterpret_cast<Product (*)[3]>(p), base, g, view.template Prepare<DataT>(next));
                            n = 3;
                        }
                        if (x.rows != 1) p[n++] = d[1];
                        CubeStage(cube, p, n, base, plan.bytes);
                        CubeStage(cube, d + 2, x.rows == 1 ? 0 : 1, base, plan.bytes);
                        cube.RetireRecord();
                        if (scan) {
                            cube.InvalidateScratch(base, plan.bytes);
                            auto old = Saved::Resolve(seq.start, seq.length, seq.firstChunk, scan - 1);
                            auto f = view.template Finalize<DataT, GateT, BetaT>(old);
                            FinalizeCube(cube, workspace + plan.finalizeOffset, plan.finalize, f);
                        }
                        cube.RetireRecord();
                    }
                    cube.InvalidateScratch(base, plan.bytes);
                    auto last = Saved::Resolve(seq.start, seq.length, seq.firstChunk, count - 1);
                    auto f = view.template Finalize<DataT, GateT, BetaT>(last);
                    FinalizeCube(cube, workspace + plan.finalizeOffset, plan.finalize, f);
                    cube.RetireRecord();
                }
                cube.RetireRecord();
            }
            cube.RetireRecord();
        }
        cube.End();
    }
    if ASCEND_IS_AIV {
        MatrixVector vector; vector.Init(workspace + g.inputs, workspace + g.results, 0, true);
        TBuf<TPosition::VECCALC> arena;
        vector.Pipe().InitBuffer(arena, DirectContributions::FLOATS * 4);
        auto scratch = arena.Get<float>();
        IO io; io.Init(vector.OperandScratch());
        for (uint32_t head = block; head < c.heads; head += blocks) {
            Views<B> view{b, c, plan, base, head};
            io.Copy<float>({base + plan.accumulator, r.paddedK + 1, 1}, {}, 1, r.paddedK + 1, true);
            Publish();
            for (uint32_t s = 0; s < c.sequences; ++s) {
                const auto seq = Metadata(b.sequenceMetadata, s, c.deviceCuMode);
                const uint32_t count = Saved::ChunkCount(seq.length);
                rebuild.VectorSequence(vector, scratch, view, seq, s);
                const uint32_t height = c.stateVFirst ? c.values : c.keys, width = c.stateVFirst ? c.keys : c.values;
                const uint32_t pitch = c.stateVFirst ? r.paddedK : r.paddedV;
                const uint64_t stateOffset = (uint64_t(s) * c.heads + head) * c.keys * c.values * 4;
                const uint64_t first = count ? view.State(0).address : base + plan.terminal;
                io.Copy<float>({first, pitch, 1}, {reinterpret_cast<uint64_t>(b.dht) + stateOffset, width, 1},
                               height, width, !b.dht);
                Publish();
                if (count) {
                    auto x = Saved::Resolve(seq.start, seq.length, seq.firstChunk, 0);
                    LoadChunk<DataT, BetaT, B>{vector.OperandScratch(), view, x}();
                    Publish();
                    Product p[4];
                    PrepareProducts(*reinterpret_cast<Product (*)[3]>(p), base, g, view.template Prepare<DataT>(x));
                    vector.RunStage(p, 3, true);
                    for (uint32_t scan = 0; scan < count; ++scan) {
                        x = Saved::Resolve(seq.start, seq.length, seq.firstChunk, scan);
                        const auto di = view.Dhu(x, count);
                        Product d[3]; DhuProducts(d, base, g, di);
                        if (scan + 1 < count) {
                            auto next = Saved::Resolve(seq.start, seq.length, seq.firstChunk, scan + 1);
                            vector.RunStage(d, 1, true);
                            LoadChunk<DataT, BetaT, B>{vector.OperandScratch(), view, next}();
                            Publish();
                            PrepareProducts(*reinterpret_cast<Product (*)[3]>(p), base, g, view.template Prepare<DataT>(next));
                            p[3] = d[1];
                            vector.RunStage(p, x.rows == 1 ? 3 : 4, true);
                        } else {
                            vector.RunStage(d, 1, true);
                            vector.RunStage(d + 1, x.rows == 1 ? 0 : 1, true);
                        }
                        vector.RunStage(d + 2, x.rows == 1 ? 0 : 1, true);
                        StateUpdate update; update.Init(scratch); update.Run(base, g, di);
                        Publish();
                        if (scan) {
                            auto old = Saved::Resolve(seq.start, seq.length, seq.firstChunk, scan - 1);
                            auto f = view.template Finalize<DataT, GateT, BetaT>(old);
                            FinalizeVector<DataT, GateT, BetaT>(vector, scratch, workspace + plan.finalizeOffset, plan.finalize, f);
                            io.Accumulate(base + plan.accumulator, base + plan.parameter, r.paddedK + 1);
                        }
                        Publish();
                    }
                    auto last = Saved::Resolve(seq.start, seq.length, seq.firstChunk, count - 1);
                    auto f = view.template Finalize<DataT, GateT, BetaT>(last);
                    FinalizeVector<DataT, GateT, BetaT>(vector, scratch, workspace + plan.finalizeOffset, plan.finalize, f);
                    io.Accumulate(base + plan.accumulator, base + plan.parameter, r.paddedK + 1);
                    Publish();
                }
                if (b.dh0) io.Copy<float>({reinterpret_cast<uint64_t>(b.dh0) + stateOffset, width, 1},
                                          {base + plan.terminal, pitch, 1}, height, width);
                Publish();
            }
            if (c.deviceCuMode) {
                const int64_t actualT = reinterpret_cast<const __gm__ int64_t *>(b.sequenceMetadata)[c.sequences];
                if (actualT >= 0 && uint64_t(actualT) < c.tokens) {
                    const uint32_t padRows = uint32_t(c.tokens - uint64_t(actualT));
                    const uint32_t kStride = c.timeMajor ? c.heads * c.keys : c.keys;
                    const uint32_t vStride = c.timeMajor ? c.heads * c.values : c.values;
                    const uint32_t gStride = c.gateTimeMajor ? c.heads * c.keys : c.keys;
                    const uint32_t bStride = c.betaTimeMajor ? c.heads : 1;
                    if (b.dq) io.template ZeroOut<DataT>(reinterpret_cast<uint64_t>(b.dq) + view.Input(uint64_t(actualT), c.keys, c.timeMajor) * sizeof(DataT), padRows, c.keys, kStride);
                    if (b.dk) io.template ZeroOut<DataT>(reinterpret_cast<uint64_t>(b.dk) + view.Input(uint64_t(actualT), c.keys, c.timeMajor) * sizeof(DataT), padRows, c.keys, kStride);
                    if (b.dv) io.template ZeroOut<DataT>(reinterpret_cast<uint64_t>(b.dv) + view.Input(uint64_t(actualT), c.values, c.timeMajor) * sizeof(DataT), padRows, c.values, vStride);
                    if (b.dg) io.template ZeroOut<GateT>(reinterpret_cast<uint64_t>(b.dg) + view.Input(uint64_t(actualT), c.keys, c.gateTimeMajor) * sizeof(GateT), padRows, c.keys, gStride);
                    if (b.db) io.template ZeroOut<BetaT>(reinterpret_cast<uint64_t>(b.db) + view.Input(uint64_t(actualT), 1, c.betaTimeMajor) * sizeof(BetaT), padRows, 1, bStride);
                }
            }
            if (b.dbias) io.Copy<float>({reinterpret_cast<uint64_t>(b.dbias) + uint64_t(head) * c.keys * 4, c.keys, 1},
                                        {base + plan.accumulator, r.paddedK + 1, 1}, 1, c.keys);
            if (b.dA) io.Copy<float>({reinterpret_cast<uint64_t>(b.dA) + head * 4, 1, 1},
                                     {base + plan.accumulator + r.paddedK * 4, 1, 1}, 1, 1);
            Publish();
        }
        vector.End();
    }
}

class RebuildVector {
    using F = AscendC::LocalTensor<float>;
    F s_;
public:
    __aicore__ inline void Init(F s) { s_ = s; }
    __aicore__ inline void Ready() {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    __aicore__ inline void Free() {
        using namespace AscendC;
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    template <class T>
    __aicore__ inline void Read(F dst, Matrix src, uint32_t row, uint32_t col, uint32_t rows, uint32_t width) {
        using namespace AscendC;
        GlobalTensor<T> gm; gm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(src.address));
        gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        constexpr uint32_t block = 32 / sizeof(T);
        const uint32_t padded = (width + block - 1) / block * block;
        auto raw = s_[8192].ReinterpretCast<T>();
        DataCopyExtParams cp{uint16_t(rows), uint32_t(width * sizeof(T)), uint32_t((src.rowStride - width) * sizeof(T)), (32 - padded) / block, 0};
        DataCopyPadExtParams<T> pad{true, 0, uint8_t(padded - width), T(0)};
        DataCopyPad(raw, gm[uint64_t(row) * src.rowStride + col], cp, pad); Ready();
        if constexpr (sizeof(T) == 4) Adds(dst, s_[8192], 0.f, rows * 32);
        else Cast(dst, raw, RoundMode::CAST_NONE, rows * 32);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    __aicore__ inline void Write(F src, Matrix dst, uint32_t row, uint32_t col, uint32_t rows, uint32_t width) {
        using namespace AscendC;
        GlobalTensor<float> gm; gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dst.address));
        gm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams cp{uint16_t(rows), width * 4, (32 - Pad8(width)) / 8, (dst.rowStride - width) * 4, 0};
        DataCopyPad(gm[uint64_t(row) * dst.rowStride + col], src, cp);
    }
    template <class GateT, class B>
    __aicore__ inline void GateAndFactors(const Views<B> &view, const Saved::Chunk &x) {
        using namespace AscendC;
        const auto &c = view.c; const auto &p = view.plan; const auto &r = p.records.record;
        const uint64_t record = view.base + p.records.Record(x.scan);
        const Matrix q{record + r.Offset(Saved::Key::Qhat), r.paddedK, 1};
        const Matrix k{record + r.Offset(Saved::Key::Khat), r.paddedK, 1};
        const auto gate = view.Derived(view.b.G, x.token, c.keys, p.rebuildG);
        const auto qg = view.Derived(view.b.qg, x.token, c.keys, p.rebuildQg);
        const auto kg = view.Derived(view.b.kg, x.token, c.keys, p.rebuildKg);
        auto g = s_, a = s_[1024], z = s_[2048], qv = s_[3072], kv = s_[4096], temp = s_[5120], bias = s_[6144], scalar = s_[6208];
        float alpha = 1.f;
        if (c.gateMode && view.b.aLog) {
            Read<float>(scalar, {reinterpret_cast<uint64_t>(view.b.aLog) + view.head * 4, 1, 1}, 0, 0, 1, 1);
            Exp(scalar, scalar, 1);
            SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0); alpha = scalar.GetValue(0);
        }
        for (uint32_t col = GetSubBlockIdx() * 32; col < c.keys; col += 64) {
            const uint32_t n = c.keys - col < 32 ? c.keys - col : 32; Free();
            if (!c.gateMode) Read<float>(g, view.CacheView(view.b.G, x.token, c.keys), 0, col, x.rows, n);
            else {
                const Matrix raw{reinterpret_cast<uint64_t>(view.b.g) + view.Input(x.token, c.keys, c.gateTimeMajor) * sizeof(GateT),
                                 c.gateTimeMajor ? c.heads * c.keys : c.keys, 1};
                Read<GateT>(g, raw, 0, col, x.rows, n);
                if (view.b.bias) {
                    Read<float>(bias, {reinterpret_cast<uint64_t>(view.b.bias) + uint64_t(view.head) * c.keys * 4, c.keys, 1}, 0, col, 1, n);
                    Add(g, g, bias, uint64_t(32), uint8_t(x.rows), {1, 1, 1, 4, 4, 0}); PipeBarrier<PIPE_V>();
                }
                if (c.gateMode == 2) {
                    Muls(g, g, alpha, x.rows * 32); PipeBarrier<PIPE_V>();
                    Abs(a, g, x.rows * 32); Mins(z, g, 0.f, x.rows * 32); PipeBarrier<PIPE_V>();
                    Muls(a, a, -1.f, x.rows * 32); PipeBarrier<PIPE_V>();
                    Exp(a, a, x.rows * 32); Exp(z, z, x.rows * 32); PipeBarrier<PIPE_V>();
                    Adds(a, a, 1.f, x.rows * 32); PipeBarrier<PIPE_V>();
                    Div(g, z, a, x.rows * 32); PipeBarrier<PIPE_V>(); Muls(g, g, c.lowerBound, x.rows * 32);
                } else {
                    Abs(a, g, x.rows * 32); PipeBarrier<PIPE_V>(); Muls(a, a, -1.f, x.rows * 32); PipeBarrier<PIPE_V>();
                    Exp(a, a, x.rows * 32); PipeBarrier<PIPE_V>(); Adds(z, a, 1.f, x.rows * 32); PipeBarrier<PIPE_V>();
                    Ln(z, z, x.rows * 32); PipeBarrier<PIPE_V>(); KDA::Arch22::Math::CorrectSmallLog1p(z, a, x.rows * 32);
                    Maxs(g, g, 0.f, x.rows * 32); PipeBarrier<PIPE_V>(); Add(g, g, z, x.rows * 32); PipeBarrier<PIPE_V>();
                    Muls(g, g, -alpha, x.rows * 32);
                }
                PipeBarrier<PIPE_V>();
                if (c.useExp2) { Muls(g, g, 1.4426950408889634f, x.rows * 32); PipeBarrier<PIPE_V>(); }
                for (uint32_t row = 1; row < x.rows; ++row) { Add(g[row * 32], g[row * 32], g[(row - 1) * 32], 32); PipeBarrier<PIPE_V>(); }
            }
            Write(g, gate, 0, col, x.rows, n); Free();
            Read<float>(qv, q, 0, col, x.rows, n); Read<float>(kv, k, 0, col, x.rows, n);
            Sub(a, g[(x.rows - 1) * 32], g, uint64_t(32), uint8_t(x.rows), {1, 1, 1, 4, 0, 4});
            Adds(temp, g, 0.f, x.rows * 32); PipeBarrier<PIPE_V>();
            if (c.useExp2) { Muls(a, a, .6931471805599453f, x.rows * 32); Muls(temp, temp, .6931471805599453f, x.rows * 32); PipeBarrier<PIPE_V>(); }
            Exp(a, a, x.rows * 32); Exp(temp, temp, x.rows * 32); PipeBarrier<PIPE_V>();
            Mul(qv, qv, temp, x.rows * 32); Mul(kv, kv, a, x.rows * 32); PipeBarrier<PIPE_V>();
            Write(qv, qg, 0, col, x.rows, n); Write(kv, kg, 0, col, x.rows, n); Free();
        }
    }
    __aicore__ inline void Difference(Matrix out, Matrix u, uint32_t rows, uint32_t width) {
        using namespace AscendC;
        for (uint32_t col = GetSubBlockIdx() * 32; col < width; col += 64) {
            const uint32_t n = width - col < 32 ? width - col : 32; Free();
            Read<float>(s_, out, 0, col, rows, n); Read<float>(s_[1024], u, 0, col, rows, n);
            Sub(s_, s_[1024], s_, rows * 32); PipeBarrier<PIPE_V>(); Write(s_, out, 0, col, rows, n); Free();
        }
    }
    __aicore__ inline void State(Matrix old, Matrix term, Matrix next, Matrix gate, uint32_t rows, uint32_t k, uint32_t v, bool vf, bool exp2) {
        if (vf) { old = old.T(); next = next.T(); }
        WideStateMerge wide; wide.Init(s_); wide.Run<false>(old, term, {}, next, gate, rows, k, v, vf, exp2, 1.f);
    }
};

template <class DataT, class GateT, class BetaT>
struct RebuildSequence {
    template <class B>
    __aicore__ inline void Products(Product (&p)[4], const Views<B> &v, const Saved::Chunk &x) const {
        const auto &c = v.c; const auto &l = v.plan.finalize;
        const uint64_t f = v.base + v.plan.finalizeOffset;
        const auto w = v.Derived(v.b.w, x.token, c.keys, v.plan.rebuildW);
        const Matrix u{v.base + v.plan.rebuildU, c.values, 1};
        const auto vn = v.Derived(v.b.vn, x.token, c.values, v.plan.rebuildVn);
        const auto kg = v.Derived(v.b.kg, x.token, c.keys, v.plan.rebuildKg);
        const Matrix term{v.base + v.plan.records.Record(0) + v.plan.records.record.Offset(Saved::State::TermQ),
                          c.stateVFirst ? v.plan.records.record.paddedK : v.plan.records.record.paddedV, 1};
        p[0] = {v.CacheView(v.b.akk, x.token, 32), {f + l.Offset(Key::Rk), l.kp, 1}, w, x.rows, c.keys, x.rows, Epilogue::Assign};
        p[1] = {p[0].a, {f + l.Offset(Value::Rv), l.vp, 1}, u, x.rows, c.values, x.rows, Epilogue::Assign};
        p[2] = {w, v.H(x), vn, x.rows, c.values, c.keys, Epilogue::Assign};
        if (c.stateVFirst) p[3] = {vn.T(), kg, term, c.values, c.keys, x.rows, Epilogue::Assign};
        else p[3] = {kg.T(), vn, term, c.keys, c.values, x.rows, Epilogue::Assign};
    }
    template <class B>
    __aicore__ inline void CubeSequence(Cube &cube, const Views<B> &v, const Sequence &seq, uint32_t) const {
        const uint32_t count = Saved::ChunkCount(seq.length); if (!count) return;
        cube.RetireRecord();
        for (uint32_t i = 0; i < count; ++i) {
            auto x = Saved::Resolve(seq.start, seq.length, seq.firstChunk, count - 1 - i);
            cube.RetireRecord(); cube.RetireRecord();
            Product p[4]; Products(p, v, x);
            CubeStage(cube, p, 2, v.base, v.plan.bytes);
            CubeStage(cube, p + 2, 1, v.base, v.plan.bytes); cube.RetireRecord();
            CubeStage(cube, p + 3, 1, v.base, v.plan.bytes); cube.RetireRecord();
        }
    }
    template <class B>
    __aicore__ inline void VectorSequence(MatrixVector &vector, AscendC::LocalTensor<float> scratch,
                                          const Views<B> &v, const Sequence &seq, uint32_t sequence) const {
        const uint32_t count = Saved::ChunkCount(seq.length); if (!count) return;
        const auto &c = v.c; const auto &r = v.plan.records.record;
        IO io; io.Init(vector.OperandScratch()); RebuildVector rv; rv.Init(scratch);
        auto first = Saved::Resolve(seq.start, seq.length, seq.firstChunk, count - 1);
        Matrix h = v.H(first); if (c.stateVFirst) h = h.T();
        const uint32_t height = c.stateVFirst ? c.values : c.keys, width = c.stateVFirst ? c.keys : c.values;
        io.Copy<float>(h, {reinterpret_cast<uint64_t>(v.b.h0) + (uint64_t(sequence) * c.heads + v.head) * c.keys * c.values * 4, width, 1}, height, width, !v.b.h0);
        Publish();
        for (uint32_t i = 0; i < count; ++i) {
            auto x = Saved::Resolve(seq.start, seq.length, seq.firstChunk, count - 1 - i);
            LoadChunk<DataT, BetaT, B>{vector.OperandScratch(), v, x, true}();
            rv.template GateAndFactors<GateT>(v, x); Publish();
            const uint64_t record = v.base + v.plan.records.Record(x.scan);
            PrepareFactors<DataT>(vector, v.plan.finalize, v.base + v.plan.finalizeOffset, x.rows,
                {record + r.Offset(Saved::Key::Khat), r.paddedK, 1}, v.Derived(v.b.G, x.token, c.keys, v.plan.rebuildG),
                {reinterpret_cast<uint64_t>(v.b.v) + v.Input(x.token, c.values, c.timeMajor) * sizeof(DataT),
                 c.timeMajor ? c.heads * c.values : c.values, 1}, record + r.small, c.useExp2);
            Product p[4]; Products(p, v, x);
            vector.RunStage(p, 2, true);
            vector.RunStage(p + 2, 1, true);
            rv.Difference(p[2].out, p[1].out, x.rows, c.values); Publish();
            vector.RunStage(p + 3, 1, true);
            Matrix next{v.base + v.plan.terminal, c.stateVFirst ? 1U : r.paddedV, c.stateVFirst ? r.paddedK : 1U};
            if (i + 1 < count) next = v.H(Saved::Resolve(seq.start, seq.length, seq.firstChunk, count - 2 - i));
            rv.State(v.H(x), p[3].out, next, v.Derived(v.b.G, x.token, c.keys, v.plan.rebuildG), x.rows, c.keys, c.values, c.stateVFirst, c.useExp2);
            Publish();
        }
    }
};

template <class DataT, class GateT, class BetaT, class B>
__aicore__ inline void RunRecompute(const B &b, const Config &c, const Plan &p, uint32_t blocks) {
    RunSaved<DataT, GateT, BetaT>(b, c, p, blocks, RebuildSequence<DataT, GateT, BetaT>{});
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
