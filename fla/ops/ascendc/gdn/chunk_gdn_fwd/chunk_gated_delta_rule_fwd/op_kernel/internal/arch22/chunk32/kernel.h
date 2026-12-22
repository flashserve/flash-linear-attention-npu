/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#pragma once
#include "vector.h"

namespace GdnC32Arch22 {
// With few heads, distribute the independent products across the entire chip.
// Only the state update stays on its owning group, in sequence order.
__aicore__ inline void RunWindow(const Args &p, const Meta &t, GM_ADDR ws, Cube &cube,
                                 Vector &vec, uint32_t core, uint32_t tasks, bool packed)
{
    uint64_t begin[GDN_C32_MAX_CHAINS], end[GDN_C32_MAX_CHAINS], base[GDN_C32_MAX_CHAINS];
    uint64_t chunks = 0, longest = 0;
    for (uint32_t i = 0; i < tasks; ++i) {
        uint32_t seq = i / t.HV;
        begin[i] = packed ? View<int64_t>(p.cu).GetValue(seq) : 0;
        end[i] = packed ? View<int64_t>(p.cu).GetValue(seq+1) : t.T;
        base[i] = chunks;
        uint64_t len = end[i] - begin[i];
        longest = longest > len ? longest : len;
        if (i % t.HV == t.HV - 1) {
            chunks += (len + t.chunkSize - 1) / t.chunkSize;
        }
    }
    if ASCEND_IS_AIV {
        if (core < tasks) {
            vec.Begin(p, t, core);
        }
    }
    uint32_t width = GDN_C32_WINDOW / tasks;
    uint32_t group = t.HV / t.HK;
    for (uint64_t wave = 0; wave < longest; wave += width * t.chunkSize) {
        for (uint32_t phase = 0; phase < 3; ++phase) {
            uint32_t stride = phase == 1 ? tasks : t.coreNum;
            uint32_t first = phase == 1 && core >= tasks ? width * tasks : core;
            for (uint32_t slot = first; slot < width * tasks; slot += stride) {
                uint32_t task = slot % tasks, head = task % t.HV;
                uint64_t batch = packed ? 0 : task / t.HV;
                uint64_t offset = wave + slot / tasks * t.chunkSize;
                uint64_t pos = begin[task] + offset;
                if (pos >= end[task]) {
                    continue;
                }
                if ASCEND_IS_AIC {
                    cube.Init(ws, slot);
                    if (phase == 0) {
                        cube.Step<true>(t.stateVFirst);
                    } else if (phase == 1) {
                        cube.Recur<true>(t.stateVFirst);
                    } else {
                        cube.Project(t.stateVFirst);
                    }
                }
                if ASCEND_IS_AIV {
                    vec.Init(ws, slot);
                    int valid = end[task] - pos < t.chunkSize ? end[task] - pos : t.chunkSize;
                    uint64_t out = (batch*t.T + pos)*t.HV + head;
                    if (phase == 0) {
                        vec.Prepare(p, t, (batch*t.HV + head)*t.T + pos, (batch*t.HK + head/group)*t.T + pos,
                                    valid, head % group == 0, true);
                    } else if (phase == 1) {
                        vec.Snapshot(p, t, (base[task] + offset/t.chunkSize)*t.HV + head);
                        vec.Recur<true>(p, t, out, valid);
                    } else {
                        vec.Project(p, t, out, valid);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
        }
    }
    if ASCEND_IS_AIV {
        if (core < tasks) {
            vec.Finish(p, t, core);
        }
    }
}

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
    if (t.coreNum > tasks) {
        RunWindow(p, t, ws, cube, vec, core, tasks, seqs != 0);
        return;
    }
    uint32_t group = t.HV / t.HK;
    // Tasks on a core visit sequences monotonically. Keep the prefix across
    // heads and advance past each prior sequence at most once per vector lane.
    uint64_t prefixSeq = 0;
    uint64_t prefixChunks = 0;
    for (uint64_t task = core; task < tasks; task += t.coreNum) {
        uint64_t seq = task / t.HV;
        uint32_t head = task % t.HV;
        uint64_t batch = seqs ? 0 : seq;
        uint64_t begin = 0, end = t.T;
        uint64_t chunk = batch * ((t.T + t.chunkSize - 1ULL) / t.chunkSize);
        if (seqs) {
            auto cu = View<int64_t>(p.cu);
            begin = cu.GetValue(seq);
            end = cu.GetValue(seq+1);
            if ASCEND_IS_AIV {
                if (t.seqNum & 0x20000000U) {
                    while (prefixSeq < seq) {
                        const uint64_t len = cu.GetValue(prefixSeq + 1) - cu.GetValue(prefixSeq);
                        prefixChunks += (len + t.chunkSize - 1) / t.chunkSize;
                        ++prefixSeq;
                    }
                    chunk = prefixChunks;
                }
            }
        }
        if ASCEND_IS_AIV {
            vec.Begin(p, t, task);
        }
        for (uint64_t pos = begin; pos < end; pos += t.chunkSize, ++chunk) {
            if ASCEND_IS_AIC {
                cube.Step(t.stateVFirst);
            }
            if ASCEND_IS_AIV {
                int valid = end-pos < t.chunkSize ? end-pos : t.chunkSize;
                vec.Snapshot(p, t, chunk*t.HV + head);
                vec.Prepare(p, t, (batch*t.HV + head)*t.T + pos, (batch*t.HK + head/group)*t.T + pos,
                            valid, head % group == 0, false);
                vec.Recur<false>(p, t, (batch*t.T + pos)*t.HV + head, valid);
            }
        }
        if ASCEND_IS_AIV {
            vec.Finish(p, t, task);
        }
    }
}
} // namespace GdnC32Arch22
