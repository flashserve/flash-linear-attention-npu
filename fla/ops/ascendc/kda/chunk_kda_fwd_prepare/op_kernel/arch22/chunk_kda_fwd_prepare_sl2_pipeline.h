// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_common.h"
#include "chunk_kda_fwd_prepare_sl2_layout.h"

namespace KdaPrepare::Arch22::Sl2 {
using namespace AscendC;
// A pair is one chunk and two adjacent value heads. Two alternating records
// let Vector prepare generation n+1 while Cube finishes inverse/WU for n.
// Stage implementations own their local TPipe events and must retire GM writes
// before the corresponding cross-core publication.
template<class VectorStage,class CubeStage>
class Pipeline {
    const PrepareKernelArgs &args_;
    const RecordLayout record_;
    uint32_t core_;
    VectorStage &vector_;
    CubeStage &cube_;
public:
    __aicore__ inline Pipeline(const PrepareKernelArgs &args,
                               VectorStage &vector,CubeStage &cube)
        :args_(args),record_(RecordFor(args.tiling.seqLen)),core_(GetBlockIdx()),vector_(vector),cube_(cube) {}

    __aicore__ inline void RunVector() {
        // In MIX_AIC_1_2 each AIV has its own physical block index.
        // Mainline K128 maps both subblocks back to the same logical AIC.
        core_=GetBlockIdx()/GetSubBlockNum();
        if(core_>=args_.tiling.usedCoreNum)return;
        const uint32_t lane=GetSubBlockIdx();
        uint32_t generation=0;
        for(uint64_t job=core_;job<WorkCount(args_.tiling);
            job+=args_.tiling.usedCoreNum,++generation) {
            const uint32_t slot=generation&1;
            const Work work=Describe(args_,job);
            // Match the mainline record-free consumer pipe: the next AIV
            // producer is MTE3. MTE2 here can leave the two-AIV join waiting
            // on a credit that does not order the payload stores.
            CrossCoreWaitFlag<0x2,PIPE_MTE3>(6+slot); // record credit
            if(work.rows && work.active[lane])vector_.Prepare(work,lane,slot);
            if(work.rows && work.active[lane])
                PublishCache(Gm<uint8_t>(args_.workspace+
                    static_cast<uint64_t>(core_)*(4*record_.bytes)+
                    static_cast<uint64_t>(2*slot+lane)*record_.bytes));
            CrossCoreSetFlag<0x2,PIPE_MTE3>(slot); // both AIV payloads join
            if(work.rows && work.active[lane])vector_.Rhs(work,lane,slot);
            CrossCoreSetFlag<0x2,PIPE_MTE3>(8+slot);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(2+slot); // score raw ready
            if(work.rows && work.active[lane])vector_.Lower(work,lane,slot);
            if(work.rows && work.active[lane])
                PublishCache(Gm<uint8_t>(args_.workspace+
                    static_cast<uint64_t>(core_)*(4*record_.bytes)+
                    static_cast<uint64_t>(2*slot+lane)*record_.bytes));
            CrossCoreSetFlag<0x2,PIPE_MTE3>(4+slot); // raw result free
        }
        CrossCoreWaitFlag<0x2,PIPE_MTE3>(6);
        CrossCoreWaitFlag<0x2,PIPE_MTE3>(7);
        vector_.Drain();
    }

    __aicore__ inline void RunCube() {
        if(core_>=args_.tiling.usedCoreNum)return;
        CrossCoreSetFlag<0x2,PIPE_FIX>(6);
        CrossCoreSetFlag<0x2,PIPE_FIX>(7);
        uint32_t generation=0;
        for(uint64_t job=core_;job<WorkCount(args_.tiling);
            job+=args_.tiling.usedCoreNum,++generation) {
            const uint32_t slot=generation&1;
            const Work work=Describe(args_,job);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(slot);
            if(work.rows) {
                if(work.active[0])cube_.Scores(work,0,slot);
                if(work.active[1])cube_.Scores(work,1,slot);
            }
            cube_.InputFree(); // final factor MTE2, before raw ready
            CrossCoreSetFlag<0x2,PIPE_FIX>(2+slot);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(8+slot);
            if(work.rows)cube_.PreloadRhs(work,slot);
            CrossCoreWaitFlag<0x2,PIPE_MTE2>(4+slot);
            if(work.rows) {
                cube_.Inverse(work,slot);
                cube_.Wu(work,slot);
            }
            cube_.RetireRecord(); // Fixpipe and relay last consumer
            CrossCoreSetFlag<0x2,PIPE_FIX>(6+slot);
        }
        cube_.Drain();
    }
};
} // namespace KdaPrepare::Arch22::Sl2
