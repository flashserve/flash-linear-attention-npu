/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */
#ifndef GDN_CHUNK64_SPARSE_PIPELINE_H
#define GDN_CHUNK64_SPARSE_PIPELINE_H

#include "sparse_common.h"
#include "sparse_consumer.h"
#include "sparse_producer.h"
#include "sparse_sync.h"

namespace GdnChunk64Sparse {

__aicore__ inline void RunProducer(const PhaseArgs &args, const FusedTilingData &td,
                                   uint32_t chain, bool idle)
{
    ProducerRole role;
    role.Init(args, td);
    role.BeginChain(args, chain, idle);
    role.Run();
}

template <bool WriteH>
__aicore__ inline void RunConsumerWithH(const PhaseArgs &args, const FusedTilingData &td,
                                        uint32_t chain, bool idle)
{
    ConsumerRole<WriteH> role;
    role.Init(args, td);
    role.BeginChain(args, chain, idle);
    role.RunPrologue();
    const int64_t chunks = role.ChunkCount();
    if ASCEND_IS_AIV {
        for (int64_t iteration = 0; iteration < td.maxChunks; ++iteration) {
            if (iteration < chunks) {
                role.RunChunk(iteration);
            } else {
                role.JoinNormalizedQKGeneration(iteration);
            }
        }
    }
    if ASCEND_IS_AIC {
        const int64_t globalPairs = (td.maxChunks + 1) / 2;
        // Prime T/APrime generations 0/1; every join below returns the
        // pair+2 credit instead of publishing its own generation.
        PrimeTAPrimeCreditsAic(globalPairs);
        for (int64_t iteration = 0; iteration < td.maxChunks; ++iteration) {
            // T and APrime mode-0 generations are pair-granular: join once per
            // pair, before the even chunk's GM->L1 T copy in RunCubePrepare.
            if ((iteration & 1) == 0) {
                JoinIterationAicCredit<PIPE_MTE2>(iteration >> 1, globalPairs);
            }
            if (iteration < chunks) {
                role.RunPrepare(iteration);
            }
            if (iteration < chunks) {
                role.RunAfterWu(iteration);
            } else if ((iteration & 1) == 0) {
                // Short and empty chains still join every global generation.
                // Use the AIC Fixpipe queue for this idle-path hand-off.
                JoinAPrimeAicCredit<PIPE_FIX>(iteration >> 1, globalPairs);
            }
        }
        // Drain the local MTE1->MTE2 guards of the final l1T_/l1APrime_ reads.
        // An odd chain leaves the final odd chunk's APrime release pending; it
        // must not leak into the next chain processed by this physical pair.
        if (chunks >= 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[0]);
            if ((chunks & 1) == 0) {
                WaitFlag<HardEvent::MTE1_MTE2>(1);
            }
            WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[1]);
        } else if (chunks == 1) {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(kConsAPrimeReleaseEventIds[0]);
        }
    }
    role.EndChain();
}

__aicore__ inline void RunConsumer(const PhaseArgs &args, const FusedTilingData &td,
                                   uint32_t chain, bool idle)
{
    // Dispatch once per pass. The false specialization contains no h-export
    // call, so the default hot path keeps its original register/codegen shape.
    if (td.writeH != 0) {
        RunConsumerWithH<true>(args, td, chain, idle);
    } else {
        RunConsumerWithH<false>(args, td, chain, idle);
    }
}

__aicore__ inline void RunSparsePipeline(const PhaseArgs &args, const FusedTilingData &td)
{
    const uint32_t group = GroupIndex();
    // Pair producer and consumer of one chain on adjacent cores (2g, 2g+1).
    // Pair s handles chains s, s+pairs, s+2*pairs, ... until all chains are done.
    const uint32_t slot = group >> 1;
    const uint32_t pairs = td.launchGroups > 1U ? (td.launchGroups >> 1) : 1U;
    for (uint32_t base = 0; base < td.chainCount; base += pairs) {
        const uint32_t chain = base + slot;
        // A trailing pass can leave a pair without a chain. It still joins all
        // mode-0 generations because those flags aggregate every launched role.
        const bool idle = chain >= td.chainCount;
        if ASCEND_IS_AIC {
            SetHF32Mode(false);
            SetFlag<HardEvent::M_MTE1>(0);
            for (int32_t region = 0; region < kL0CReleaseEventCount; ++region) {
                SetFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[region]);
            }
        }
        if ((group & 1U) == 0U) {
            RunProducer(args, td, chain, idle);
        } else {
            RunConsumer(args, td, chain, idle);
        }
        // Balance every local pipeline generation before reusing this pair.
        if ASCEND_IS_AIV {
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
        if ASCEND_IS_AIC {
            WaitFlag<HardEvent::M_MTE1>(0);
            for (int32_t region = 0; region < kL0CReleaseEventCount; ++region) {
                WaitFlag<HardEvent::FIX_M>(kL0CReleaseEventIds[region]);
            }
        }
    }
}

} // namespace GdnChunk64Sparse

#endif // GDN_CHUNK64_SPARSE_PIPELINE_H
