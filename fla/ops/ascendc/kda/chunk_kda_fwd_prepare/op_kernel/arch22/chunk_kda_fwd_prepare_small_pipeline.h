// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_small_layout.h"

namespace KdaPrepare::Arch22::Small {
using namespace AscendC;

// One MIX group owns a chunk and two adjacent heads. The two generations
// remain independent records. Flags 0..13 are cross-core flags, not TPipe
// HardEvent IDs. Both AIV lanes participate even when the second head is a
// dummy, so ready/consumed denotes the last real producer/consumer.
template<class VectorStage, class CubeStage>
class Pipeline {
    const PrepareKernelArgs &args_;
    VectorStage &vector_;
    CubeStage &cube_;
    const bool needsTail_;
public:
    __aicore__ inline Pipeline(const PrepareKernelArgs &args,
                               VectorStage &vector, CubeStage &cube)
        : args_(args), vector_(vector), cube_(cube),
          needsTail_(args.tiling.keyDim != Pad(args.tiling.keyDim) ||
                     args.tiling.valueDim != PadValue(args.tiling.valueDim)) {}

    __aicore__ inline void RunVector() {
        const uint32_t core = GetBlockIdx() / GetSubBlockNum();
        if (core >= args_.tiling.usedCoreNum) return;
        const uint32_t lane = GetSubBlockIdx();
        uint32_t generation = 0;
        for (uint64_t job = core; job < WorkCount(args_.tiling);
             job += args_.tiling.usedCoreNum, ++generation) {
            const uint32_t slot = generation & 1;
            const Work work = Describe(args_, job);
            CrossCoreWaitFlag<0x2, PIPE_MTE3>(6 + slot); // record free
            if (work.rows && work.active[lane]) vector_.Prepare(work, lane, slot);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(slot); // two-AIV payload join
            // The previous generation's W/U tail relay uses its own record.
            // Current Prepare is published. Retire the previous tail before
            // RHS so Cube can consume this payload while RHS is produced.
            // TailStore's raw/conversion scratch is refilled by RHS below.
            if (generation && needsTail_) {
                const uint32_t previous = (generation - 1) & 1;
                const Work old = Describe(args_, job - args_.tiling.usedCoreNum);
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(10 + previous); // W/U ready
                if (old.rows && old.active[lane])
                    vector_.TailStore(old, lane, previous);
                CrossCoreSetFlag<0x2, PIPE_MTE3>(12 + previous); // consumed
            }

            if (work.rows && work.active[lane]) vector_.Rhs(work, lane, slot);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(8 + slot); // two-AIV RHS join

            CrossCoreWaitFlag<0x2, PIPE_MTE2>(2 + slot); // score raw ready
            if (work.rows && work.active[lane]) vector_.Lower(work, lane, slot);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(4 + slot); // lower ready
        }
        if (generation && needsTail_) {
            const uint32_t last = (generation - 1) & 1;
            const uint64_t lastJob = core +
                static_cast<uint64_t>(generation - 1) * args_.tiling.usedCoreNum;
            const Work work = Describe(args_, lastJob);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(10 + last);
            if (work.rows && work.active[lane]) vector_.TailStore(work, lane, last);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(12 + last);
        }
        // Consume returned or unused seeds for both slots before exit.
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(6);
        CrossCoreWaitFlag<0x2, PIPE_MTE3>(7);
        vector_.Drain();
    }

    __aicore__ inline void RunCube() {
        const uint32_t core = GetBlockIdx();
        if (core >= args_.tiling.usedCoreNum) return;
        CrossCoreSetFlag<0x2, PIPE_FIX>(6);
        CrossCoreSetFlag<0x2, PIPE_FIX>(7);
        uint32_t generation = 0;
        for (uint64_t job = core; job < WorkCount(args_.tiling);
             job += args_.tiling.usedCoreNum, ++generation) {
            const uint32_t slot = generation & 1;
            const Work work = Describe(args_, job);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(slot); // both payloads
            if (work.rows) {
                if (work.active[0]) cube_.Scores(work, 0, slot);
                if (work.active[1]) cube_.Scores(work, 1, slot);
            }
            cube_.InputFree();
            CrossCoreSetFlag<0x2, PIPE_FIX>(2 + slot);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(8 + slot); // RHS ready
            if (work.rows) cube_.PreloadRhs(work, slot);
            CrossCoreWaitFlag<0x2, PIPE_MTE2>(4 + slot); // Lower ready
            if (work.rows) {
                cube_.Inverse(work, slot);
                cube_.Wu(work, slot);
            }
            cube_.ResultReady();
            if (needsTail_) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(10 + slot); // W/U relay ready
                CrossCoreWaitFlag<0x2, PIPE_MTE2>(12 + slot); // both stores done
            }
            cube_.RetireRecord();
            CrossCoreSetFlag<0x2, PIPE_FIX>(6 + slot);
        }
        cube_.Drain();
    }
};

} // namespace KdaPrepare::Arch22::Small
