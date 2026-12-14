/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include "vector.h"

namespace GdnC32Arch22 {
__aicore__ inline void Run(const Args &p, const Meta &t, GM_ADDR ws)
{
    TPipe pipe;
    Cube cube;
    Vector vec;
    uint32_t core = GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
        vec.Init(ws, core);
        vec.Setup(pipe);
    }
    if ASCEND_IS_AIC {
        cube.Init(ws, core);
        cube.Setup(pipe);
    }
    uint32_t seqs = t.seqNum & 0x0fffffffU;
    uint64_t tasks = static_cast<uint64_t>(seqs ? seqs : t.B) * t.HV;
    uint32_t group = t.HV / t.HK;
    for (uint64_t task = core; task < tasks; task += t.coreNum) {
        uint64_t seq = task / t.HV;
        uint32_t head = task % t.HV;
        uint64_t batch = seqs ? 0 : seq;
        uint64_t begin = 0, end = t.T;
        uint64_t chunk = batch * ((t.T + 31ULL) / BT);
        if (seqs) {
            auto cu = View<int64_t>(p.cu);
            begin = cu.GetValue(seq);
            end = cu.GetValue(seq+1);
            if (t.seqNum & 0x20000000U) {
                for (uint32_t s = 0; s < seq; ++s) {
                    chunk += (cu.GetValue(s+1) - cu.GetValue(s) + BT-1) / BT;
                }
            }
        }
        if ASCEND_IS_AIV {
            vec.Begin(p, t, task);
        }
        for (uint64_t pos = begin; pos < end; pos += BT, ++chunk) {
            if ASCEND_IS_AIC {
                cube.Step(t.stateVFirst);
            }
            if ASCEND_IS_AIV {
                vec.Step(p, t, (batch*t.HV + head)*t.T + pos, (batch*t.HK + head/group)*t.T + pos,
                         (batch*t.T + pos)*t.HV + head, chunk*t.HV + head,
                         end-pos < BT ? end-pos : BT, head % group == 0);
            }
        }
        if ASCEND_IS_AIV {
            vec.Finish(p, t, task);
        }
    }
}
} // namespace GdnC32Arch22
