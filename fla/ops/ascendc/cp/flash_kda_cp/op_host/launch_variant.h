// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "op_api/flash_kda_cp.h"
#include "../op_kernel/prepare_policy.h"

namespace FlashKdaCp {
struct ForwardArgs {
    aclrtStream stream;
    uint64_t ffts;
    uint8_t *arena, *q, *k, *v, *g, *beta, *aLog, *out, *meta;
    int epoch;
    int primary = 0, aux = 0;
    // Separate host meanings. Only one scalar crosses each kernel ABI.
    int splitMode = 0, channelLevels = 0;
    uint8_t *extension = nullptr;
};

bool LaunchExtended(uint64_t key, const ForwardArgs &args, uint8_t *bias, uint8_t *initial, uint8_t *final);
bool LaunchIO(uint64_t key, const ForwardArgs &args, uint8_t *bias, uint8_t *initial, uint8_t *final);
bool LaunchSegments(uint64_t key, const ForwardArgs &args, uint8_t *bias, uint8_t *initial, uint8_t *final);
bool LaunchPacked(uint64_t key, const ForwardArgs &args, uint8_t *bias, uint8_t *initial, uint8_t *final);

template<int RouteId, bool Assisted, bool UseMultiRoot = false, bool Ragged = false>
void LaunchVariant(const ForwardArgs &a)
#ifndef FLA_CP_SEPARATE_VARIANTS
{
    static_assert(!UseMultiRoot || RouteId == FLASH_KDA_CP_SCAN || RouteId == FLASH_KDA_CP_ZIGZAG);
    static_assert(!Ragged || RouteId == FLASH_KDA_CP_COLUMNS || RouteId == FLASH_KDA_CP_PAIRED);
#ifdef FLA_CP_SLICE
    KdaCpSlice<FLA_CP_GATE_VARIANT><<<a.primary, nullptr, a.stream>>>(a.ffts, a.arena, a.q, a.k, a.v, a.g, a.beta, a.aLog,
        a.out, a.meta, a.epoch, a.primary, a.extension, a.channelLevels);
#elif defined(FLA_CP_ZIGZAG)
    static_assert(!Assisted && !Ragged);
    if constexpr (RouteId == FLASH_KDA_CP_ZIGZAG_C1) {
        KdaCpZigzagC1<FLA_CP_GATE_VARIANT><<<a.primary, nullptr, a.stream>>>(a.ffts, a.arena, a.q, a.k, a.v, a.g,
            a.beta, a.aLog, a.out, a.meta, a.epoch, a.primary, a.extension, a.channelLevels);
    } else {
        static_assert(RouteId == FLASH_KDA_CP_ZIGZAG);
        KdaCpZigzag<FLA_CP_GATE_VARIANT, UseMultiRoot><<<a.primary, nullptr, a.stream>>>(a.ffts, a.arena, a.q, a.k, a.v, a.g,
            a.beta, a.aLog, a.out, a.meta, a.epoch, a.primary, a.extension, a.channelLevels);
    }
#else
    if constexpr (RouteId == FLASH_KDA_CP_COLUMNS) {
        KdaCpColumns<FLA_CP_GATE_VARIANT, Assisted, Ragged>
            <<<a.primary + a.aux, nullptr, a.stream>>>(a.ffts, a.arena, a.q, a.k, a.v, a.g, a.beta, a.aLog,
                                                a.out, a.meta, a.epoch, a.primary, a.aux, a.splitMode);
    } else {
        constexpr bool cut = RouteId != FLASH_KDA_CP_SCAN;
        constexpr bool pair = RouteId == FLASH_KDA_CP_PAIRED;
        KdaCpScan<FLA_CP_GATE_VARIANT, 0, cut, Assisted, pair, UseMultiRoot, Ragged>
            <<<a.primary + a.aux, nullptr, a.stream>>>(a.ffts, a.arena, a.q, a.k, a.v, a.g, a.beta, a.aLog,
                                                a.out, a.meta, a.epoch, a.primary, a.aux, a.splitMode
#ifdef FLA_CP_SCAN_VARIANT
                                                , a.extension
#endif
                                                );
    }
#endif
}
#else
;
#endif
} // namespace FlashKdaCp
