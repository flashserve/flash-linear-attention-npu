// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Generalized P32 launch: mode->template mapping and per-block task loop.
// Modes: 1=K64/N64 2=K128/N64 3=K64/N32 4=K128/N32 5=K256/N32
//        6=K64/V32 N64 adapter (VALIDN=32, private H snapshot)
//        7=K60/N64 pack 8=K100/N64 pack (bounded W/kg pack, real strides)
#include "probe.h"
#include "pack.h"

namespace GDN::Arch22::FwdHGen {
template <int M>
struct Mode;
// Per-mode record bytes must equal the host-side FwdHP32GenRecordBytes table.
template <>
struct Mode<1> {
    static constexpr int Q = 64, N = 64, VALIDN = 64;
    static constexpr bool ADAPT = false;
    static constexpr uint32_t SLOT_BYTES = (64 * 64 + 64 * 64 + 64 * 64 + 64) * 4;
    static_assert(SLOT_BYTES == 49408, "record size mismatch with host policy");
};
template <>
struct Mode<2> {
    static constexpr int Q = 128, N = 64, VALIDN = 64;
    static constexpr bool ADAPT = false;
    static constexpr uint32_t SLOT_BYTES = (64 * 64 + 64 * 64 + 128 * 64 + 64) * 4;
    static_assert(SLOT_BYTES == 65792, "record size mismatch with host policy");
};
template <>
struct Mode<3> {
    static constexpr int Q = 64, N = 32, VALIDN = 32;
    static constexpr bool ADAPT = false;
    static constexpr uint32_t SLOT_BYTES = (64 * 32 + 64 * 32 + 64 * 32 + 64) * 4;
    static_assert(SLOT_BYTES == 24832, "record size mismatch with host policy");
};
template <>
struct Mode<4> {
    static constexpr int Q = 128, N = 32, VALIDN = 32;
    static constexpr bool ADAPT = false;
    static constexpr uint32_t SLOT_BYTES = (64 * 32 + 64 * 32 + 128 * 32 + 64) * 4;
    static_assert(SLOT_BYTES == 33024, "record size mismatch with host policy");
};
template <>
struct Mode<5> {
    static constexpr int Q = 256, N = 32, VALIDN = 32;
    static constexpr bool ADAPT = false;
    static constexpr uint32_t SLOT_BYTES = (64 * 32 + 64 * 32 + 256 * 32 + 64) * 4;
    static_assert(SLOT_BYTES == 49408, "record size mismatch with host policy");
};
template <>
struct Mode<6> {
    static constexpr int Q = 64, N = 64, VALIDN = 32;
    static constexpr bool ADAPT = true;
    static constexpr uint32_t SLOT_BYTES =
        (64 * 64 + 64 * 64 + 64 * 64 + 64 + 64 * 64 + 64 * 64 + 64 * 64) * 4;
    static_assert(SLOT_BYTES == 98560, "record size mismatch with host policy");
};
template <>
struct Mode<7> {
    static constexpr int Q = 64, N = 64, VALIDN = 64; // pack: runtime validN
    static constexpr bool ADAPT = false, PACK = true;
    static constexpr uint32_t SLOT_BYTES =
        (64 * 64 + 64 * 64 + 64 * 64 + 64 + 64 * 64 + 64 * 64 + 64 * 64) * 4;
    static_assert(SLOT_BYTES == 98560, "record size mismatch with host policy");
};
template <>
struct Mode<8> {
    static constexpr int Q = 128, N = 64, VALIDN = 64; // pack: runtime validN
    static constexpr bool ADAPT = false, PACK = true;
    static constexpr uint32_t SLOT_BYTES =
        (64 * 64 + 64 * 64 + 128 * 64 + 64 + 64 * 128 + 64 * 128 + 128 * 64) * 4;
    static_assert(SLOT_BYTES == 164096, "record size mismatch with host policy");
};
template <>
struct Mode<9> {
    static constexpr int Q = 64, N = 64, VALIDN = 64;
    static constexpr bool ADAPT = false;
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
    constexpr int Q = Mode<M>::Q, N = Mode<M>::N, VALIDN = Mode<M>::VALIDN;
    constexpr bool ADAPT = Mode<M>::ADAPT;
    constexpr bool PACK = (M == 7 || M == 8);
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
            } else if constexpr (PACK) {
                PackWork<Q> work(args, task);
                if(work.chunks)PackCubeWork<Q>(op, args, work, core);
            } else {
                Work<Q, N, VALIDN, ADAPT> work(args, task);
                if(work.chunks)CubeWork<Q, N, VALIDN, ADAPT>(op, args, work, core);
            }
        }
        op.End();
    }
    if ASCEND_IS_AIV {
        core /= 2;
        const uint32_t lane = AscendC::GetSubBlockIdx();
        if constexpr (PACK || DIRECT_SMALL) {
            PackVector<Q, DIRECT_SMALL> op(pipe);
            op.Init();
            for (uint32_t task = core; task < tasks; task += args.blocks) {
                PackWork<Q> work(args, task);
                op.Run(args, work, core, lane);
            }
        } else {
            Vector<Q, N, VALIDN, ADAPT> op(pipe);
            op.Init();
            for (uint32_t task = core; task < tasks; task += args.blocks) {
                Work<Q, N, VALIDN, ADAPT> work(args, task);
                op.Run(args, work, core, lane);
            }
        }
    }
}
} // namespace GDN::Arch22::FwdHGen
