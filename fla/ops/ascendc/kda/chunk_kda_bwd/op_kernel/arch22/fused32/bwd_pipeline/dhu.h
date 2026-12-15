// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "prepare.h"
#include "state_merge.h"
namespace KDA::Arch22::Fused32::BackwardPipeline {
struct DhuInputs {
    Matrix kg, qg, w, gate, grad, local, next, previous;
    uint32_t rows, keys, values, scan;
    float scale;
    bool exp2, vFirst;
    bool padded=false;
};

__aicore__ inline void DhuProducts(Product (&p)[3], uint64_t base,
    const Saved::GroupLayout &g, const DhuInputs &x) {
    const uint64_t record = base + g.Record(x.scan);
    const Matrix du{record + g.record.Offset(Saved::Value::Du), g.record.paddedV, 1};
    const Matrix term{record + g.record.Offset(Saved::State::TermQ),
                      x.vFirst ? g.record.paddedK : g.record.paddedV, 1};
    p[0] = {x.kg, x.next, du, x.rows, x.values, x.keys,
            Epilogue::Add, 1.f, x.local.address};
    if(x.padded) {p[0].a={record+g.record.Offset(Saved::Key::Kg),g.record.paddedK,1};p[0].m=16;}
    // MatrixVector writes contiguous physical output rows. Swap operands for
    // V-first output, rather than pretending its colStride is supported.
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
                            (pitch - MatrixEngine::Pad8(cols)) / 8, 0};
        DataCopyPadExtParams<float> pad{true, 0, uint8_t(MatrixEngine::Pad8(cols) - cols), 0.f};
        DataCopyPad(dst, source[uint64_t(row) * m.rowStride + col], cp, pad);
    }
public:
    static constexpr uint32_t BYTES = WideStateMerge::BYTES;
    __aicore__ inline void Init(F scratch) { scratch_ = scratch; }
    __aicore__ inline void Run(uint64_t base, const Saved::GroupLayout &g, const DhuInputs &x) {
        using namespace AscendC;
        const uint32_t lane = GetSubBlockIdx();
        auto state = scratch_, term = scratch_[1024], weight = scratch_[2048], decay = scratch_[3072];
        const Matrix next = x.vFirst ? x.next.T() : x.next;
        const Matrix previous = x.vFirst ? x.previous.T() : x.previous;
        const Matrix q{base + g.Record(x.scan) + g.record.Offset(Saved::State::TermQ),
                       x.vFirst ? g.record.paddedK : g.record.paddedV, 1};
        if(x.rows!=1) {
            WideStateMerge wide;wide.Init(scratch_);
            wide.Run<true>(next,q,previous,previous,x.gate,x.rows,x.keys,x.values,x.vFirst,x.exp2,x.scale);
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
                if(x.rows==1) {
                    auto qv=scratch_[3104],wv=scratch_[3136],dov=scratch_[3168],duv=scratch_[3200];
                    auto qb=scratch_[3232],wb=scratch_[3488];
                    Read(qv,x.qg,0,x.vFirst?col:row,1,x.vFirst?nc:nr,32);
                    Read(wv,x.w,0,x.vFirst?col:row,1,x.vFirst?nc:nr,32);
                    Read(dov,x.grad,0,x.vFirst?row:col,1,x.vFirst?nr:nc,32);
                    Read(duv,x.local,0,x.vFirst?row:col,1,x.vFirst?nr:nc,32);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Brcb(qb,x.vFirst?dov:qv,uint8_t((nr+7)/8),{1,8});
                    Brcb(wb,x.vFirst?duv:wv,uint8_t((nr+7)/8),{1,8});PipeBarrier<PIPE_V>();
                    Mul(term,x.vFirst?qv:dov,qb,uint64_t(32),uint8_t(nr),{1,1,0,4,0,1});
                    Mul(weight,x.vFirst?wv:duv,wb,uint64_t(32),uint8_t(nr),{1,1,0,4,0,1});
                    PipeBarrier<PIPE_V>();
                } else {
                    Read(term, q, row, col, nr, nc, 32);
                    Read(weight, previous, row, col, nr, nc, 32);
                }
                Read(decay, x.gate, x.rows - 1, x.vFirst ? col : row, 1, x.vFirst ? nc : nr, 32);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (x.exp2) { Muls(decay, decay, .6931471805599453f, 32); PipeBarrier<PIPE_V>(); }
                Exp(decay, decay, 32); PipeBarrier<PIPE_V>();
                if (x.vFirst) {
                    Mul(state, state, decay, uint64_t(32), uint8_t(nr), {1, 1, 1, 4, 4, 0});
                } else {
                    // Each scalar becomes one 32-byte block. Four state blocks
                    // in a row reuse it; the next repeat advances one block.
                    auto broadcast = decay[32];
                    Brcb(broadcast, decay, uint8_t((nr + 7) / 8), {1, 8});
                    PipeBarrier<PIPE_V>();
                    Mul(state, state, broadcast, uint64_t(32), uint8_t(nr), {1, 1, 0, 4, 4, 1});
                }
                Muls(term, term, x.scale, nr * 32); PipeBarrier<PIPE_V>();
                Add(state, state, term, nr * 32); PipeBarrier<PIPE_V>();
                Sub(state, state, weight, nr * 32);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams cp{uint16_t(nr), nc * 4, (32 - MatrixEngine::Pad8(nc)) / 8,
                                    (previous.rowStride - nc) * 4, 0};
                DataCopyPad(destination[uint64_t(row) * previous.rowStride + col], state, cp);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
};

__aicore__ inline void RunDhu(GM_ADDR workspace, const Saved::GroupLayout &g, const DhuInputs &x) {
    using namespace AscendC;
    Product p[3]; DhuProducts(p, reinterpret_cast<uint64_t>(workspace), g, x);
    uint64_t packets = 0, outputs = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        outputs += MatrixEngine::Tiles(p[i]);
        packets += MatrixEngine::Tiles(p[i]) * ((MatrixEngine::Pad8(p[i].k) + 127) / 128);
    }
    if ASCEND_IS_AIC {
        MatrixEngine::Cube cube; cube.Init(workspace + g.inputs, workspace + g.results, packets, outputs);
        for (uint32_t i = 0; i < 3; ++i) {
            for (uint32_t j = 0; j < MatrixEngine::Tiles(p[i]); ++j) {
                auto t = MatrixEngine::GetTile(p[i], j);
                cube.Multiply(t.mp, t.np, MatrixEngine::Pad8(p[i].k), p[i].a.rowStride == 1, p[i].b.rowStride == 1);
            }
            if (i == 0 || i == 2) cube.RetireRecord();
        }
        cube.RetireRecord(); cube.End();
    }
    if ASCEND_IS_AIV {
        MatrixEngine::MatrixVector vector; vector.Init(workspace + g.inputs, workspace + g.results, outputs);
        TBuf<TPosition::VECCALC> storage; vector.Pipe().InitBuffer(storage, StateUpdate::BYTES);
        vector.Run(p[0]); // dU is an input of W.T @ dU.
        vector.RunStage(p + 1, 2);
        StateUpdate update; update.Init(storage.Get<float>());
        update.Run(reinterpret_cast<uint64_t>(workspace), g, x);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(Saved::RETIRE_READY);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(Saved::RETIRE_ACK);
    }
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
