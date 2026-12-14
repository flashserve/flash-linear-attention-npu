/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 */

#ifndef CHUNK_KDA_FWD_FINALIZE_KERNEL_H
#define CHUNK_KDA_FWD_FINALIZE_KERNEL_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "chunk_kda_fwd_finalize_cube.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "arch92/chunk_kda_fwd_finalize_vec.h"
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/chunk_kda_fwd_finalize_vec.h"
#endif

namespace KdaFinalize {

template <bool UseAivInputMover, bool StateVFirst, bool OutputSequenceMajor>
__aicore__ inline void RunFinalize(const FinalizeArgs &args)
{
    if ASCEND_IS_AIC {
        FinalizeCube<StateVFirst, OutputSequenceMajor, UseAivInputMover> cube;
        cube.Init(args);
        cube.Process();
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
    if constexpr (UseAivInputMover) {
        if ASCEND_IS_AIV {
            Arch92::FinalizeInputMover<StateVFirst> inputMover;
            inputMover.Init(args);
            inputMover.Process();
        }
    }
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if constexpr (UseAivInputMover) {
        if ASCEND_IS_AIV {
            Arch35::FinalizeInputMover<StateVFirst> inputMover;
            inputMover.Init(args);
            inputMover.Process();
        }
    }
#endif
}

template <bool UseAivInputMover>
__aicore__ inline void DispatchFinalize(const FinalizeArgs &args)
{
    if (args.tiling.stateVFirst) {
        if (args.tiling.outputSequenceMajor) {
            RunFinalize<UseAivInputMover, true, true>(args);
        } else {
            RunFinalize<UseAivInputMover, true, false>(args);
        }
    } else if (args.tiling.outputSequenceMajor) {
        RunFinalize<UseAivInputMover, false, true>(args);
    } else {
        RunFinalize<UseAivInputMover, false, false>(args);
    }
}

} // namespace KdaFinalize

// KV256 C64 implementation.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
namespace KdaFinalize::P32 {
using namespace AscendC;

// AIV epilogue used only by the pairMode fallback: each lane owns 32 output
// columns, reads both products (QH and AV) into two VECIN banks, adds them in
// FP32, casts once (CAST_RINT) to OutputT, and stores with the real output strides.
template <class OutputT>
class FinalizeVector {
    TPipe &pipe_;
    TQue<QuePosition::VECIN, 2> in_;
    TQue<QuePosition::VECOUT, 1> out_;
    TBuf<TPosition::VECCALC> sumBuf_;

public:
    __aicore__ explicit FinalizeVector(TPipe &pipe) : pipe_(pipe) {}

    __aicore__ inline void Init()
    {
        pipe_.InitBuffer(in_, 2, kAivInBytes);
        pipe_.InitBuffer(out_, 1, kRows * 32 * sizeof(OutputT));
        pipe_.InitBuffer(sumBuf_, kAivInBytes);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kFreeFlag[0]);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kFreeFlag[1]);
    }

    __aicore__ inline void Store(const Work &w, uint32_t lane, uint32_t valid,
                                 LocalTensor<OutputT> out, GM_ADDR outGm)
    {
        out_.EnQue(out);
        out = out_.DeQue<OutputT>();
        GlobalTensor<OutputT> og;
        og.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT *>(outGm));
        if (valid == 32) {
            DataCopyExtParams oc{static_cast<uint16_t>(w.rows),
                                 static_cast<uint32_t>(32 * sizeof(OutputT)),
                                 0,
                                 static_cast<uint32_t>((w.outRowStride - 32) *
                                                       sizeof(OutputT)),
                                 0};
            DataCopyPad(og[w.outOff + lane * 32], out, oc);
        } else {
            // Non-32B-aligned column tails: per-row stores (the proven
            // blockCount=1 pattern); the padded columns stay in UB only.
            for (uint32_t r = 0; r < w.rows; ++r) {
                DataCopyExtParams oc{1,
                                     static_cast<uint32_t>(valid * sizeof(OutputT)),
                                     0, 0, 0};
                DataCopyPad(og[w.outOff + r * w.outRowStride + lane * 32],
                            out[r * 32], oc);
            }
        }
        out_.FreeTensor(out);
    }

    // Pair fallback epilogue: both products of the pair are read before the
    // FP32 add; the single result-free release follows the store of the sum.
    __aicore__ inline void RunPair(const Work &w, uint32_t slot, uint32_t lane,
                                   GM_ADDR pairQh, GM_ADDR pairAv, GM_ADDR outGm,
                                   uint32_t delay)
    {
        CrossCoreWaitFlag<0x2, PIPE_MTE2>(kReadyFlag[slot]);
        if (lane == 1 && delay != 0) {
            BusyWait(delay);
        }
        const uint32_t col0 = lane * 32;
        const uint32_t valid = w.n > col0 ? (w.n - col0 < 32 ? w.n - col0 : 32) : 0;
        if (valid > 0) {
            DataCopyExtParams cp{static_cast<uint16_t>(w.rows),
                                 static_cast<uint32_t>(32 * sizeof(float)),
                                 static_cast<uint32_t>((kTile - 32) * sizeof(float)),
                                 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            auto inQh = in_.AllocTensor<float>();
            GlobalTensor<float> gQh;
            gQh.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pairQh));
            DataCopyPad(inQh, gQh[col0], cp, pad);
            in_.EnQue(inQh);
            auto inAv = in_.AllocTensor<float>();
            GlobalTensor<float> gAv;
            gAv.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pairAv));
            DataCopyPad(inAv, gAv[col0], cp, pad);
            in_.EnQue(inAv);
            inQh = in_.DeQue<float>();
            inAv = in_.DeQue<float>();
            auto sum = sumBuf_.Get<float>();
            Add(sum, inQh, inAv, w.rows * 32);
            PipeBarrier<PIPE_V>();
            in_.FreeTensor(inQh);
            in_.FreeTensor(inAv);
            auto out = out_.AllocTensor<OutputT>();
            if constexpr(sizeof(OutputT)==sizeof(float))
                Adds(out,sum,0.0F,w.rows*32);
            else Cast(out, sum, RoundMode::CAST_RINT, w.rows * 32);
            Store(w, lane, valid, out, outGm);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(kFreeFlag[slot]);
    }
};

template <class OutputT>
__aicore__ inline void RunAic(const P32Tiling &t, GM_ADDR q, GM_ADDR aqk, GM_ADDR vNew,
                              GM_ADDR h, GM_ADDR out, GM_ADDR workspace)
{
    TPipe pipe;
    FinalizeCube cube(pipe);
    cube.Init(t.headOnly);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    if (core >= t.usedCoreNum) {
        cube.End();
        return;
    }
    GM_ADDR base = workspace + t.workspaceOffset;
    const uint64_t worksPerChunkHead = t.headOnly ? 1 : t.valueTiles;
    const uint64_t total =
        static_cast<uint64_t>(t.batch) * t.totalChunks * t.heads * worksPerChunkHead;
    const uint32_t perCore = kPairPerCoreBytes;
    P32Tiling tw = t;
    tw.valueTiles = t.headOnly ? 1 : t.valueTiles;
    uint32_t gen = 0;
    if (t.headOnly && !t.pairMode) {
        if (core < total) {
            Work cur(tw, static_cast<uint32_t>(core));
            uint32_t resSlot = 0;
            cube.LoadResident(q, aqk, t.keyDim, cur.mp, cur.rows, t.keyDim,
                              cur.qOff, cur.aqkOff, resSlot);
            for (uint64_t work = core; work < total; work += t.usedCoreNum) {
                const uint64_t nextWork = work + t.usedCoreNum;
                const bool hasNext = nextWork < total;
                Work next = hasNext ? Work(tw, static_cast<uint32_t>(nextWork)) : cur;
                cube.template ConsumeWorkHeadOnly<OutputT>(
                    t, cur, resSlot, gen, vNew, h, out, hasNext, next, q, aqk);
                gen += t.valueTiles;
                cur = next;
                resSlot ^= 1;
            }
        }
    } else {
        for (uint64_t work = core; work < total; work += t.usedCoreNum) {
            Work w(tw, static_cast<uint32_t>(work));
            const uint32_t slot = gen % 2;
            if (t.pairMode) {
                GM_ADDR result = base + static_cast<uint64_t>(core) * perCore + slot * (perCore / 2);
                cube.ProcessWorkPair(t, w, slot, q, aqk, vNew, h, result,
                                     result + kResultBytes);
            } else {
                cube.template ProcessWorkDirect<OutputT>(t, w, slot, q, aqk, vNew, h, out);
            }
            ++gen;
        }
    }
    if (t.pairMode) {
        CrossCoreWaitFlag<0x2, PIPE_FIX>(kFreeFlag[0]);
        CrossCoreWaitFlag<0x2, PIPE_FIX>(kFreeFlag[1]);
    }
    cube.End();
}

template <class OutputT>
__aicore__ inline void RunAiv(const P32Tiling &t, GM_ADDR out, GM_ADDR workspace)
{
    if (!t.pairMode) {
        return;
    }
    TPipe pipe;
    FinalizeVector<OutputT> vec(pipe);
    vec.Init();
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx()) / 2;
    const uint32_t lane = static_cast<uint32_t>(GetSubBlockIdx());
    if (core >= t.usedCoreNum) {
        return;
    }
    GM_ADDR base = workspace + t.workspaceOffset;
    const uint64_t worksPerChunkHead = t.headOnly ? 1 : t.valueTiles;
    const uint64_t total =
        static_cast<uint64_t>(t.batch) * t.totalChunks * t.heads * worksPerChunkHead;
    const uint32_t perCore = kPairPerCoreBytes;
    uint32_t gen = 0;
    for (uint64_t work = core; work < total; work += t.usedCoreNum) {
        P32Tiling tw = t;
        tw.valueTiles = t.headOnly ? 1 : t.valueTiles;
        Work w(tw, static_cast<uint32_t>(work));
        const uint32_t slot = gen % 2;
        GM_ADDR result = base + static_cast<uint64_t>(core) * perCore + slot * (perCore / 2);
        vec.RunPair(w, slot, lane, result, result + kResultBytes, out, t.aiv1Delay);
        ++gen;
    }
}

template <class OutputT>
__aicore__ inline void RunP32(GM_ADDR q, GM_ADDR aqk, GM_ADDR vNew, GM_ADDR h, GM_ADDR out,
                              GM_ADDR cuSeqlens, GM_ADDR chunkIndices, GM_ADDR workspace,
                              const KdaFinalize::ChunkKdaFwdFinalizeTilingData &td)
{
    P32Tiling t;
    t.batch = td.batch;
    t.seqNum = td.seqNum;
    t.heads = td.valueHeadNum;
    t.seqLen = td.seqLen;
    t.totalChunks = td.totalChunks;
    t.usedCoreNum = td.usedCoreNum;
    t.keyDim = td.keyDim;
    t.valueDim = td.valueDim;
    t.valueTiles = (td.valueDim + kTile - 1) / kTile;
    t.outputSequenceMajor = td.outputSequenceMajor;
    t.stateVFirst = td.stateVFirst;
    t.pairMode = td.p32PairFallback;
    t.headOnly = td.p32HeadOnly && !td.p32PairFallback;
    t.isVarLen = td.isVarLen;
    t.cuSeqlens = cuSeqlens;
    t.chunkIndices = chunkIndices;
    t.workspaceOffset = td.p32WorkspaceOffset;
    if ASCEND_IS_AIC {
        RunAic<OutputT>(t, q, aqk, vNew, h, out, workspace);
    } else {
        RunAiv<OutputT>(t, out, workspace);
    }
}

} // namespace KdaFinalize::P32
#endif


#endif // CHUNK_KDA_FWD_FINALIZE_KERNEL_H
