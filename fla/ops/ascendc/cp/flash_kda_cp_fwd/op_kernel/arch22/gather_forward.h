// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "affine_product.h"
#include "../affine_rows.h"
#include "../forward_schedule.h"
#include "chunk32_state.h"

namespace KcpShmem {

template<bool Cube>
class ForwardComputeArch22 {
    static constexpr uint32_t kDim = KcpStateArch22::kDim;
    static constexpr uint16_t kAffineInput = 13;
    static constexpr uint16_t kAffineOutput = 14;

public:
    __aicore__ inline ForwardComputeArch22(const GatherForward& p, GM_ADDR workspace, uint32_t worker, uint32_t lane)
        : p_(p), prepare_(workspace), state_(workspace + p.workers * KcpStateArch22::kPrepareGroupBytes),
          worker_(worker), lane_(lane)
    {}

    __aicore__ inline void Summary(uint32_t slot)
    {
        RunRecurrence<false>(p_.segments - 1, nullptr, p_.Slot(slot));
    }

    __aicore__ inline void RunSegment(uint32_t segment, bool initial)
    {
        RunRecurrence<true>(segment, initial ? p_.State(0) : nullptr, p_.saveFinal ? p_.finalState : nullptr);
    }

    __aicore__ inline void Merge()
    {
        for (uint32_t head = worker_; head < p_.heads; head += p_.workers) {
            SeedState(p_.firstSource, head);
            for (uint32_t source = p_.firstSource + 1; source < p_.rank; ++source) {
                ScanApply<false>(source, head);
            }
        }
    }

    __aicore__ inline void SeedState(uint32_t slot, uint32_t head)
    {
        if constexpr (!Cube) {
            MovePrefixRows(p_.State(head), p_.Slot(slot, head), lane_, kDim, 2 * kDim);
        }
    }

    template<bool Compose>
    __aicore__ inline void ScanApply(uint32_t slot, uint32_t head)
    {
        auto* earlier = p_.Slot(slot, head);
        auto* later = Compose ? p_.Slot(p_.window.signals, head) : earlier;
        auto* state = p_.State(head);
        auto* product = p_.arena + p_.window.scratch + uint64_t{worker_} * kPrefixWorker;
        constexpr uint32_t cols = Compose ? 2 * kDim : kDim;
        constexpr uint32_t matrixOffset = kDim * sizeof(float);
        if constexpr (Cube) {
            CrossCoreWaitFlag<2, PIPE_MTE2>(kAffineInput);
            AffineProductArch22{}.template Run<cols>(later + matrixOffset, Compose ? earlier : state, product);
            CrossCoreSetFlag<2, PIPE_FIX>(kAffineOutput);
        } else {
            CrossCoreSetFlag<2, PIPE_MTE3>(kAffineInput);
            CrossCoreWaitFlag<2, PIPE_MTE2>(kAffineOutput);
            if constexpr (Compose) {
                MovePrefixRows(later + matrixOffset, product + matrixOffset, lane_, cols, cols);
                MovePrefixRows(later, product, lane_, cols, cols, later);
            } else {
                MovePrefixRows(state, product, lane_, kDim, kDim, later);
            }
        }
    }

private:
    template<bool Forward>
    __aicore__ inline void RunRecurrence(uint32_t segment, GM_ADDR initial, GM_ADDR end)
    {
        using namespace KcpStateArch22;
        const uint32_t first = segment * p_.heads;
        const WorkRange range{p_.offsets, p_.tokens, p_.heads, p_.workers, first, first + p_.heads};
        if constexpr (Cube) {
            RecurrenceCube<Forward> cube(state_);
            RunCube(range, prepare_, cube);
        } else {
            const Input raw{p_.q, p_.k, p_.gate, p_.beta, p_.alpha, p_.bias,
                            p_.gateFlags, p_.inputStrides, p_.lowerBound};
            RecurrenceLayout layout{p_.tokens, p_.heads, p_.heads, Forward ? 0U : first,
                                    p_.inputStrides, p_.stateVFirst};
            if constexpr (Forward) {
                layout.chunkStates = p_.caches.h;
                if (layout.chunkStates != nullptr) {
                    const auto* offsets = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
                    layout.segmentStart = offsets[segment];
                    for (uint32_t previous = 0; previous < segment; ++previous) {
                        const uint32_t length = offsets[previous + 1] - offsets[previous];
                        layout.firstChunk += (length + kChunk32 - 1) / kChunk32;
                    }
                }
            }
            RecurrenceVector<Forward> vector(p_.v, initial, state_, p_.output, end, p_.queryScale, layout);
            RunVector(raw, range, prepare_, vector);
        }
    }

    const GatherForward& p_;
    GM_ADDR prepare_;
    GM_ADDR state_;
    uint32_t worker_;
    uint32_t lane_;
};

__aicore__ inline void RunGatherForwardArch22(const GatherForward& p, GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const uint32_t worker = GetBlockIdx();
        ForwardComputeArch22<true> compute(p, workspace, worker, 0);
        RunForwardSchedule<true>(p, compute, worker, 0);
    }
    if ASCEND_IS_AIV {
        const uint32_t worker = GetBlockIdx() / GetSubBlockNum();
        const uint32_t lane = GetSubBlockIdx();
        ForwardComputeArch22<false> compute(p, workspace, worker, lane);
        RunForwardSchedule<false>(p, compute, worker, lane);
    }
}

} // namespace KcpShmem
