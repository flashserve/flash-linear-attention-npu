// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "../saved_contract.h"
#include "../p64/matrix_stages.h"

namespace KDA::Arch22::Fused32::BackwardPipeline {
namespace MatrixEngine = KDA::Arch22::Pipeline64;
using MatrixEngine::Matrix;
using MatrixEngine::Product;
using MatrixEngine::Epilogue;
__aicore__ inline bool PaddedSingle(uint32_t rows,uint32_t k,uint32_t v) {
    return rows==1 && k>=16 && v>=16 && k%8==0 && v%8==0;
}

struct PrepareInputs {
    Matrix aqk, vnew, grad, h;
    uint32_t rows, keys, values, scan;
    float scale;
    bool padded=false;
};

__aicore__ inline void PrepareProducts(Product (&p)[3], uint64_t base,
    const Saved::GroupLayout &g, const PrepareInputs &x) {
    const auto &r = g.record;
    const uint64_t record = base + g.Record(x.scan);
    const Matrix grad{record + r.Offset(Saved::Value::Do), r.paddedV, 1};
    // Aqk already includes scale. Only the score derivative multiplies scale.
    p[0] = {x.aqk.T(), grad, {record + r.Offset(Saved::Value::Du), r.paddedV, 1},
            x.rows, x.values, x.rows, Epilogue::Assign};
    p[1] = {grad, x.vnew.T(), {record + r.Offset(Saved::Score::Ds), 32, 1},
            x.rows, x.rows, x.values, Epilogue::ScaleLower, x.scale};
    p[2] = {grad, x.h.T(), {record + r.Offset(Saved::Key::Dq), r.paddedK, 1},
            x.rows, x.keys, x.values, Epilogue::Assign};
    if(x.padded) {
        p[0].a={record+r.Offset(Saved::Score::Aqk),32,1};
        p[0].m=16;p[0].k=8;p[2].m=16;
    }
}

// Both AIVs promote their continuous 32-column half of every value tile.
// Input strides refer to elements of GradT; the private record remains FP32.
template<class GradT>
__aicore__ inline void PromoteGradient(AscendC::LocalTensor<float> scratch,
    uint64_t base, const Saved::GroupLayout &g, const PrepareInputs &x) {
    using namespace AscendC;
    const uint32_t lane = GetSubBlockIdx();
    const uint64_t record = base + g.Record(x.scan);
    GlobalTensor<GradT> input;
    GlobalTensor<float> output, score;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ GradT *>(x.grad.address));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record + g.record.Offset(Saved::Value::Do)));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record + g.record.Offset(Saved::Score::Ds)));
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    score.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    auto raw = scratch[1024].ReinterpretCast<GradT>();
    for (uint32_t col = lane * 32; col < x.values; col += 64) {
        const uint32_t n = x.values - col < 32 ? x.values - col : 32;
        constexpr uint32_t block = 32 / sizeof(GradT);
        const uint32_t aligned = (n + block - 1) / block * block;
        DataCopyExtParams cp{uint16_t(x.rows), uint32_t(n * sizeof(GradT)),
            uint32_t((x.grad.rowStride - n) * sizeof(GradT)), (32 - aligned) / block, 0};
        DataCopyPadExtParams<GradT> pad{true, 0, uint8_t(aligned - n), GradT(0)};
        DataCopyPad(raw, input[col], cp, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr(sizeof(GradT) == 4) Adds(scratch, scratch[1024], 0.f, x.rows * 32);
        else Cast(scratch, raw, RoundMode::CAST_NONE, x.rows * 32);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        cp = {uint16_t(x.rows), n * 4, (32 - MatrixEngine::Pad8(n)) / 8,
              (g.record.paddedV - n) * 4, 0};
        DataCopyPad(output[col], scratch, cp);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    // Each lane clears 16 score columns. Do not reuse C64's 32-column clear:
    // its stride would overwrite another C32 score plane.
    Duplicate(scratch, 0.f, x.rows * 16);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams clear{uint16_t(x.rows), 16 * 4, 0, 16 * 4, 0};
    DataCopyPad(score[lane * 16], scratch, clear);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

// Stage acceptance entry; the full executor reuses PromoteGradient and
// PrepareProducts with its persistent matrix engine and three-record schedule.
template<class GradT>
struct PreparePrefetch {
    static constexpr bool ACTIVE = true;
    AscendC::LocalTensor<float> scratch;
    uint64_t base;
    Saved::GroupLayout layout;
    PrepareInputs next;
    __aicore__ inline void operator()() {
        PromoteGradient<GradT>(scratch,base,layout,next);
    }
};

template<class GradT, bool Prefetch = false>
__aicore__ inline void RunPrepare(GM_ADDR workspace, const Saved::GroupLayout &g,
                                  const PrepareInputs &x) {
    using namespace AscendC;
    Product products[3];
    PrepareProducts(products, reinterpret_cast<uint64_t>(workspace), g, x);
    uint64_t packets = 0, outputs = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        const auto n = MatrixEngine::Tiles(products[i]);
        outputs += n;
        packets += n * ((MatrixEngine::Pad8(products[i].k) + 127) / 128);
    }
    if ASCEND_IS_AIC {
        MatrixEngine::Cube cube;
        cube.Init(workspace + g.inputs, workspace + g.results, packets, outputs);
        cube.RetireRecord();
        for (uint32_t i = 0; i < 3; ++i) {
            const auto &p = products[i];
            for (uint32_t j = 0; j < MatrixEngine::Tiles(p); ++j) {
                const auto t = MatrixEngine::GetTile(p, j);
                cube.Multiply(t.mp, t.np, MatrixEngine::Pad8(p.k),
                              p.a.rowStride == 1, p.b.rowStride == 1);
            }
        }
        cube.RetireRecord(); cube.End();
    }
    if ASCEND_IS_AIV {
        MatrixEngine::MatrixVector vector;
        vector.Init(workspace + g.inputs, workspace + g.results, outputs);
        TBuf<TPosition::VECCALC> promotion;
        vector.Pipe().InitBuffer(promotion, 8 * 1024);
        PromoteGradient<GradT>(promotion.Get<float>(), reinterpret_cast<uint64_t>(workspace), g, x);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(Saved::RETIRE_READY);
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(Saved::RETIRE_ACK);
        // Three independent products share the two-result queue. No matrix-
        // boundary retirement: Vector epilogues overlap following Cube work.
        if constexpr(Prefetch) {
            PrepareInputs next=x; ++next.scan;
            PreparePrefetch<GradT> callback{vector.OperandScratch(),reinterpret_cast<uint64_t>(workspace),g,next};
            vector.RunStage(products,3,false,callback);
        } else vector.RunStage(products, 3);
    }
}
} // namespace KDA::Arch22::Fused32::BackwardPipeline
