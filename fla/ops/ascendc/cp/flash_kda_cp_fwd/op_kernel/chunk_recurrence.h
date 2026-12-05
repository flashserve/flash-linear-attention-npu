// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "forward_exchange.h"
#include "arch22/chunk32_state.h"

namespace KcpShmem {

template<bool Cube, bool Forward>
__aicore__ inline void RunChunkRecurrence(const GatherForward& p, GM_ADDR workspace,
    uint32_t segment, GM_ADDR initial, GM_ADDR end)
{
    using namespace KcpStateArch22;
    const uint32_t first = segment * p.heads;
    const WorkRange range{p.offsets, p.tokens, p.heads, p.workers, first, first + p.heads};
    const bool relativeScores = !p.safeGate || !p.useGateInKernel;
    GM_ADDR state = workspace + p.workers * kPrepareGroupBytes;
    if constexpr (Cube) {
        RecurrenceCube<Forward> cube(state);
        RunCube(range, workspace, cube, relativeScores);
    } else {
        const auto* caches = Forward && p.caches.h0 != nullptr ? &p.caches : nullptr;
        const Input raw{p.q, p.k, p.gate, p.beta, p.alpha, p.bias,
                        p.gateFlags, p.inputStrides, p.lowerBound, p.useGateInKernel, relativeScores, caches};
        RecurrenceLayout layout{p.tokens, p.heads, p.heads, Forward ? 0U : first, p.inputStrides, p.stateVFirst};
        layout.relativeScores = relativeScores;
        if constexpr (Forward) {
            layout.caches = caches;
            layout.saveH0 = caches != nullptr && segment == 0;
            layout.chunkStates = p.caches.h;
            if (layout.chunkStates != nullptr) {
                const auto* offsets = reinterpret_cast<__gm__ const int32_t*>(p.offsets);
                layout.segmentStart = offsets[segment];
                for (uint32_t previous = 0; previous < segment; ++previous) {
                    const uint32_t length = offsets[previous + 1] - offsets[previous];
                    layout.firstChunk += (length + kChunk32 - 1) / kChunk32;
                }
            }
        }
        RecurrenceVector<Forward> vector(p.v, initial, state, p.output, end, p.queryScale, layout);
        RunVector(raw, range, workspace, vector);
    }
}

} // namespace KcpShmem
