// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Generalized P32 launch: mode->template mapping and per-block task loop.
#include "probe.h"
#include "pack.h"

namespace GDN::Arch22::FwdHGen {
template <int M>
struct Mode;
// Per-mode record bytes must equal the host-side FwdHP32GenRecordBytes table.
template <>
struct Mode<1> {
    static constexpr int Q = 64, N = 64;
    static constexpr uint32_t SLOT_BYTES = (64 * 64 + 64 * 64 + 64 * 64 + 64) * 4;
    static_assert(SLOT_BYTES == 49408, "record size mismatch with host policy");
};
template <>
struct Mode<2> {
    static constexpr int Q = 128, N = 64;
    static constexpr uint32_t SLOT_BYTES = (64 * 64 + 64 * 64 + 128 * 64 + 64) * 4;
    static_assert(SLOT_BYTES == 65792, "record size mismatch with host policy");
};
template <>
struct Mode<3> {
    static constexpr int Q = 64, N = 32;
    static constexpr uint32_t SLOT_BYTES = (64 * 32 + 64 * 32 + 64 * 32 + 64) * 4;
    static_assert(SLOT_BYTES == 24832, "record size mismatch with host policy");
};
template <>
struct Mode<9> {
    static constexpr int Q = 64, N = 64;
    static constexpr uint32_t SLOT_BYTES = (64 * 64 + 64 * 64 + 64 * 64 + 64) * 4;
    static_assert(SLOT_BYTES == 49408, "record size mismatch with host policy");
};
template <>
struct Mode<10> : Mode<1> {}; // K60/V60 dense direct qualification
template <>
struct Mode<11> : Mode<2> {}; // K100/V100 dense direct qualification
template <>
struct Mode<12> : Mode<1> {}; // K60/V60 packed direct qualification
template <>
struct Mode<13> : Mode<2> {}; // K100/V100 packed direct qualification
template <>
struct Mode<14> : Mode<3> {}; // K64/V32 packed N32 qualification
template <>
struct Mode<15> : Mode<2> {}; // K128/V128 packed direct qualification

template <int M>
__aicore__ inline void Launch(const Args &args) {
    constexpr int Q = Mode<M>::Q, N = Mode<M>::N;
    constexpr bool DIRECT_SMALL = (M >= 10 && M <= 13);
    AscendC::TPipe pipe;
    uint32_t core = AscendC::GetBlockIdx();
    const uint32_t vtiles = (args.vdim + 63) / 64;
    const uint32_t tasks = args.batch * args.heads * vtiles;
    if ASCEND_IS_AIC {
        Cube<Q, N> op(pipe);
        op.Init();
        for (uint32_t task = core; task < tasks; task += args.blocks) {
            if constexpr (DIRECT_SMALL) {
                PackWork<Q> work(args, task);
                if(work.chunks)DirectCubeWork<Q>(op, args, work, core);
            } else {
                Work<Q, N> work(args, task);
                if(work.chunks)CubeWork<Q, N>(op, args, work, core);
            }
        }
        op.End();
    }
    if ASCEND_IS_AIV {
        core /= 2;
        const uint32_t lane = AscendC::GetSubBlockIdx();
        if constexpr (DIRECT_SMALL) {
            PackVector<Q> op(pipe);
            op.Init();
            for (uint32_t task = core; task < tasks; task += args.blocks) {
                PackWork<Q> work(args, task);
                op.Run(args, work, core, lane);
            }
        } else {
            Vector<Q, N> op(pipe);
            op.Init();
            for (uint32_t task = core; task < tasks; task += args.blocks) {
                Work<Q, N> work(args, task);
                op.Run(args, work, core, lane);
            }
        }
    }
}
} // namespace GDN::Arch22::FwdHGen
