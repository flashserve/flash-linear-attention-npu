// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "../saved_operations.h"

#ifdef __aicore__
#define KDA_BWD_SCHEDULE __aicore__ inline
#else
#define KDA_BWD_SCHEDULE inline
#endif

namespace KDA::Arch22::Fused32::BackwardPipeline {
using Saved::Chunk;
using Saved::Operation;

// This schedule specifies submission order, not a barrier after every product.
// The executor must submit the following independent product before consuming
// a pending result whenever credit and data dependencies permit it.
enum class Action : uint32_t {
    Load, InitializeDnext, Product, PrepareFinalize, FinishFinalize, Retire,
};
struct Command {
    Action action;
    Chunk chunk;
    Operation operation;
};

// All participants generate the same finite command stream. Record release is
// explicit, so neither input_free nor result_free can retire a chunk. No global
// synchronization is implied: one workgroup owns the entire sequence/head.
class Schedule {
    uint64_t start_, firstChunk_;
    uint32_t length_;

    template<class Sink>
    KDA_BWD_SCHEDULE void Emit(Sink &sink, Action action, uint32_t scan,
                               Operation op = Operation::PrepareV) const {
        sink(Command{action, Saved::Resolve(start_, length_, firstChunk_, scan), op});
    }
    template<class Sink>
    KDA_BWD_SCHEDULE void Prepare(Sink &sink, uint32_t scan) const {
        Emit(sink, Action::Product, scan, Operation::PrepareV);
        Emit(sink, Action::Product, scan, Operation::PrepareScore);
        Emit(sink, Action::Product, scan, Operation::PrepareQ);
    }
    template<class Sink>
    KDA_BWD_SCHEDULE void Finalize(Sink &sink, uint32_t scan) const {
        Emit(sink, Action::Product, scan, Operation::FinalizeW);
        Emit(sink, Action::Product, scan, Operation::FinalizeKg);
        Emit(sink, Action::Product, scan, Operation::FinalizeAk);
        Emit(sink, Action::Product, scan, Operation::FinalizeAv);
        Emit(sink, Action::Product, scan, Operation::FinalizeMiddle);
        // This product's consumer applies strict_lower before any score stage.
        Emit(sink, Action::Product, scan, Operation::FinalizeL);
        Emit(sink, Action::Product, scan, Operation::FinalizeRk);
        // Rv remains live through FinalizeAv; only now may Drv overwrite it.
        Emit(sink, Action::Product, scan, Operation::FinalizeRv);
        Emit(sink, Action::FinishFinalize, scan);
        Emit(sink, Action::Retire, scan);
    }
public:
    KDA_BWD_SCHEDULE Schedule(uint64_t start, uint32_t length, uint64_t firstChunk)
        : start_(start), firstChunk_(firstChunk), length_(length) {}

    template<class Sink>
    KDA_BWD_SCHEDULE void Run(Sink &sink) const {
        const uint32_t count = Saved::ChunkCount(length_);
        if (!count) return; // The caller handles the empty sequence's dh0.
        Emit(sink, Action::Load, 0);
        Emit(sink, Action::InitializeDnext, 0);
        Prepare(sink, 0);
        for (uint32_t scan = 0; scan < count; ++scan) {
            // This GEMM can run while AIV loads P(scan+1) and forms Rk/Rv
            // for F(scan-1). Dnext(scan) remains immutable until F retires.
            Emit(sink, Action::Product, scan, Operation::DhuV);
            if (scan + 1 < count) Emit(sink, Action::Load, scan + 1);
            if (scan) Emit(sink, Action::PrepareFinalize, scan - 1);
            if (scan + 1 < count) Prepare(sink, scan + 1);
            Emit(sink, Action::Product, scan, Operation::DhuQ);
            // Executor writes Dprev into the next record.Dnext. At the final
            // chunk use a separate terminal destination, never (scan+1)%3:
            // that ring slot can still hold the pending Finalize record.
            Emit(sink, Action::Product, scan, Operation::DhuW);
            if (scan) Finalize(sink, scan - 1);
        }
        Emit(sink, Action::PrepareFinalize, count - 1);
        Finalize(sink, count - 1);
    }
};
} // namespace KDA::Arch22::Fused32::BackwardPipeline
#undef KDA_BWD_SCHEDULE
